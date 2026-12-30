"""Two robots in one window, FIXED iTHOR kitchen (NO procedural generation): deterministic classroom demo.

    Left:   Robot 1 (the home robot: memory + house knowledge + rules + pre-check)
    Right:  Robot 2 (the new robot: no context)
    Bottom: SHARED command box. Enter -> the command goes to both robots.
            "!1 command" goes to Robot 1 only, "!2 command" to Robot 2 only. "/..." is a raw program.

Determinism
    * Scene: iTHOR FloorPlan<N> (hand-designed, identical on every launch). NO object is REMOVED from the
      scene: in this Unity build, metadata generation after RemoveFromScene crashes with a
      NullReferenceException and Python gets a TimeoutError after 100 s (Player.log). That is why scenario C
      asks for an appliance that iTHOR never has (Dishwasher).
    * The demo objects (Fork, Mug, Bread) are placed on every launch on the microwave's counter, next to
      the microwave, at the SAME spots; microwave and fridge start closed, the microwave empty and off.
    * LLM: --llm replay (default) -> the program generated and recorded during rehearsal is replayed as is
      (demo/llm_cache.json); with no recording the live LLM is called and recorded. The screen shows "LLM recorded".
    * Pick up / put / open are targeted by name (the matching object in reach) and, if they miss, retried
      with the camera tilted (robot_dsl._act).

Running (WSL, ~/procthor-env):
    python demo_duo.py --scan                      # FloorPlan1-30: list suitable kitchens
    python demo_duo.py --floorplan 1 --learn       # Robot 1 explores the house, memory is saved (once)
    python demo_duo.py --floorplan 1 --llm record  # rehearsal: type the scenarios, LLM outputs are recorded
    python demo_duo.py --floorplan 1               # classroom: recorded programs are replayed
Keys: Enter send | ESC stop running programs | F2 camera (3rd/1st person) | F3 small 1st-person window
      | F5 save Robot 1 memory | F10 quit
"""
import argparse
import json
import math
import os
import re
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

os.environ.setdefault("MESA_D3D12_DEFAULT_ADAPTER_NAME", "NVIDIA")  # use the GTX 1650

import pygame
from ai2thor.controller import Controller

import ai_control
import demo_robot
import llm_client
import robot_map
import scene_setup
import sim_sensors
import walk_house as wh

ROOT = Path(__file__).resolve().parent
# demo objects placed next to the microwave (scenario B: Fork, scenario C: Mug). Scenario A (Cup vs Mug) was
# dropped from the class demo, so Cup is no longer moved (it also fell off the counter in FloorPlan25).
KEY_TYPES = ("Fork", "Mug", "Bread")
TARGET_A = "CoffeeMachine"                     # scenario A target (FloorPlan1 has NO DiningTable)
NEEDED = ("Microwave", "Fridge", "CounterTop", TARGET_A) + KEY_TYPES
SENSE_EVERY = 3
PITCH_MIN, PITCH_MAX = -30.0, 60.0
BAR_H = 64                                     # height of the shared command box at the bottom
HINT = "Enter: both    !1 / !2: one robot    ESC: stop    F10: quit"
MAP_LABELS = set(KEY_TYPES) | {"Microwave", "Fridge", TARGET_A, "Dishwasher"}


# --------------------------------------------------------------------------------------
# Scene
# --------------------------------------------------------------------------------------
def _first(ev, t):
    xs = sorted((o for o in ev.metadata["objects"] if o["objectType"] == t), key=lambda o: o["objectId"])
    return xs[0] if xs else None


def _hd(a, b):
    return math.hypot(a["x"] - b["x"], a["z"] - b["z"])


def _bottom(o):
    """Height of the object's bottom face above the floor (m); None if unknown."""
    bb = o.get("axisAlignedBoundingBox") or {}
    c, sz = bb.get("center"), bb.get("size")
    return (c["y"] - sz["y"] / 2) if c and sz else None


MW_MAX_BOTTOM = 1.1       # the robot cannot reliably reach a microwave mounted higher than this
# a demo object is only put on a counter spot whose horizontal distance to the nearest spot the robot can stand
# on is at most this. FloorPlan25: the Mug landed in the counter's far corner, 1.03 m from the nearest standable
# spot -> out of interaction range, no robot could pick it up (Fork 0.71 m and Bread 0.46 m worked).
REACH_MAX = 0.70


def _microwave_counter(ev, mw):
    """The counter the microwave stands on (or the counter closest to it)."""
    parents = set(mw.get("parentReceptacles") or [])
    cts = sorted((o for o in ev.metadata["objects"] if o["objectType"] == "CounterTop"),
                 key=lambda o: o["objectId"])
    on = [o for o in cts if o["objectId"] in parents]
    if on:
        return on[0]
    return min(cts, key=lambda o: _hd(o["position"], mw["position"])) if cts else None


def _place(c, o, p):
    """Put the object on a counter spot (NO removal). -> success?"""
    pos = dict(x=p["x"], y=p["y"] + 0.02, z=p["z"])
    res = c.step(action="PlaceObjectAtPoint", objectId=o["objectId"], position=pos)
    if not res.metadata["lastActionSuccess"]:
        res = c.step(action="TeleportObject", objectId=o["objectId"], position=pos,
                     rotation=o["rotation"], forceAction=True)
    return res.metadata["lastActionSuccess"], res.metadata.get("errorMessage")


def setup_kitchen(c, floorplan):
    """Brings the scene to the SAME start state every time. No object is removed (see module note).
    -> (event, report)"""
    ev = c.reset(scene=f"FloorPlan{floorplan}")
    rep = {"floorplan": floorplan, "placed": [], "warnings": []}
    for o in list(ev.metadata["objects"]):         # doors closed, microwave off
        if o["objectType"] in demo_robot.CONTAINERS:
            if o.get("isToggled"):
                ev = c.step(action="ToggleObjectOff", objectId=o["objectId"], forceAction=True)
            if o.get("isOpen"):
                ev = c.step(action="CloseObject", objectId=o["objectId"], forceAction=True)
    mw = _first(ev, "Microwave")
    if mw is None:
        rep["warnings"].append("no Microwave in this FloorPlan")
        return ev, rep
    ct = _microwave_counter(ev, mw)
    if ct is None:
        rep["warnings"].append("no CounterTop")
        return ev, rep
    b = _bottom(mw)
    if b is not None and b > MW_MAX_BOTTOM:
        rep["warnings"].append(f"Microwave is mounted high (bottom {b:.2f} m): hard to reach; "
                               f"run --scan and pick another FloorPlan")
    r = c.step(action="GetSpawnCoordinatesAboveReceptacle", objectId=ct["objectId"], anywhere=True)
    pts = [p for p in (r.metadata.get("actionReturn") or []) if isinstance(p, dict)]
    mp = mw["position"]
    pts.sort(key=lambda p: (round(_hd(p, mp), 3), round(p["x"], 3), round(p["z"], 3)))
    stand = c.step(action="GetReachablePositions").metadata.get("actionReturn") or []

    def reach_d(p):                                  # horizontal distance to the nearest spot the robot can stand on
        return min((_hd(p, q) for q in stand), default=99.0)

    # candidate spots next to the microwave AND within reach of a standable spot
    near = [p for p in pts if 0.45 <= _hd(p, mp) <= 1.3 and reach_d(p) <= REACH_MAX]
    chosen = []
    moved = set()
    for t in KEY_TYPES:
        o = _first(ev, t)
        if o is None:
            rep["warnings"].append(f"no {t} in this FloorPlan")
            continue
        err = "no free spot next to the microwave"
        for p in near:                               # if it does not fit, try the next suitable spot
            if any(_hd(p, q) < 0.25 for q in chosen):
                continue
            ok, err = _place(c, o, p)
            if ok:
                chosen.append(p)
                moved.add(o["objectId"])
                rep["placed"].append(t)
                break
        else:
            rep["warnings"].append(f"{t} could not be placed: {err}")
    # the microwave starts empty: its contents are NOT removed, they are moved to counter spots far from it
    inside = [o for o in ev.metadata["objects"]
              if o["objectId"] in set(mw.get("receptacleObjectIds") or []) and o["objectId"] not in moved]
    if inside:
        far = [p for p in reversed(pts) if _hd(p, mp) > 1.0 and all(_hd(p, q) >= 0.25 for q in chosen)]
        for o, p in zip(sorted(inside, key=lambda o: o["objectId"]), far):
            ok, err = _place(c, o, p)
            if ok:
                moved.add(o["objectId"])
                rep["placed"].append(f"{o['objectType']} (out of microwave)")
            else:
                rep["warnings"].append(f"{o['objectType']} still in microwave: {err}")
    if moved:
        scene_setup._settle(c, moved)
    ev = c.step(action="Pass")
    # check: are the demo objects really on the microwave counter and visible (not in a closed cabinet)
    byid = {o["objectId"]: o for o in ev.metadata["objects"]}
    for t in KEY_TYPES:
        o = _first(ev, t)
        if o is None:
            continue
        parents = o.get("parentReceptacles") or []
        if sim_sensors._enclosed(o, byid):
            rep["warnings"].append(f"{t} is inside a closed container ({', '.join(parents)})")
        elif ct["objectId"] not in parents:
            rep["warnings"].append(f"{t} is not on the microwave counter (on: {', '.join(parents) or 'nothing'})")
        if reach_d(o["position"]) > REACH_MAX:
            rep["warnings"].append(f"{t} is out of reach ({reach_d(o['position']):.2f} m from the nearest standable spot)")
    if _first(ev, TARGET_A) is None:
        rep["warnings"].append(f"no {TARGET_A} (scenario A target) in this FloorPlan")
    return ev, rep


def scene_bounds(ev, m=0.3):
    b = ev.metadata.get("sceneBounds") or {}
    cen, size = b.get("center"), b.get("size")
    if not cen or not size:
        p = ev.metadata["agent"]["position"]
        return p["x"] - 3, p["x"] + 3, p["z"] - 3, p["z"] + 3
    return (cen["x"] - size["x"] / 2 + m, cen["x"] + size["x"] / 2 - m,
            cen["z"] - size["z"] / 2 + m, cen["z"] + size["z"] / 2 - m)


def scan(c):
    """Scan the FloorPlan1-30 kitchens: mark the ones suitable for the demo."""
    print(f"{'scene':<12} {'microwave':<10} {'bot(m)':>6}  {'fork mug bread fridge':<22} {'coffee':<6} "
          f"{'mw empty':<8}")
    good, rows = [], []
    for fp in range(1, 31):
        ev = c.reset(scene=f"FloorPlan{fp}")
        types = {o["objectType"] for o in ev.metadata["objects"]}
        mw = _first(ev, "Microwave")
        on_ct = bool(mw) and any(str(pid).startswith("CounterTop") for pid in (mw.get("parentReceptacles") or []))
        h = (_bottom(mw) if mw and _bottom(mw) is not None else mw["position"]["y"]) if mw else float("nan")
        have = " ".join("+" if t in types else "-" for t in ("Fork", "Mug", "Bread", "Fridge"))
        ok = bool(mw) and on_ct and h < MW_MAX_BOTTOM and all(t in types for t in NEEDED)
        if ok:
            good.append(fp)
        if mw and h == h:
            rows.append((h, fp, [t for t in NEEDED if t not in types]))
        print(f"FloorPlan{fp:<3} {('counter' if on_ct else ('other' if mw else 'NONE')):<10} {h:6.2f}  "
              f"{have:<22} {('yes' if TARGET_A in types else 'no'):<6} "
              f"{('no' if mw and mw.get('receptacleObjectIds') else 'yes'):<8} {'<- OK' if ok else ''}")
    print("\nSuitable (microwave on the counter, mounted low; Fork/Mug/Bread/Fridge/CoffeeMachine present):",
          good or "-")
    print("Scenario A: 'Pick up the coffee cup and put it in the coffee machine' "
          "(most iTHOR kitchens have no DiningTable).")
    best = min((r for r in rows if r[1] in good), default=None)      # among the suitable ones, the lowest microwave
    if best is None:
        print()
        print("None is fully suitable. The 5 scenes with the lowest microwave (missing objects alongside):")
        for h, fp, miss in sorted(rows)[:5]:
            print(f"  FloorPlan{fp}: microwave bottom edge {h:.2f} m, missing: {', '.join(miss) or '-'}")
        return
    fp = best[1]
    print()
    print(f"Recommended: FloorPlan{fp} (microwave bottom edge {best[0]:.2f} m). In order:")
    print(f"  python demo_duo.py --floorplan {fp} --learn            # Robot 1 learns the house once (saves itself when done / F5)")
    print(f"  python demo_duo.py --floorplan {fp} --llm record       # rehearsal: type the scenarios")
    print(f"  python demo_duo.py --floorplan {fp}                    # classroom")


# --------------------------------------------------------------------------------------
# LLM recording / replay
# --------------------------------------------------------------------------------------
class LLMCache:
    def __init__(self, path):
        self.path = Path(path)
        self.lock = threading.Lock()
        try:
            self.data = json.loads(self.path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            self.data = {}

    @staticmethod
    def key(profile, floorplan, prompt):
        return f"{profile}|FloorPlan{floorplan}|{' '.join(prompt.lower().split())}"

    def get(self, k):
        with self.lock:
            return self.data.get(k)

    def put(self, k, code):
        with self.lock:
            self.data[k] = {"code": code, "model": llm_client.model_name(),
                            "saved": time.strftime("%Y-%m-%d %H:%M")}
            self.path.parent.mkdir(parents=True, exist_ok=True)
            self.path.write_text(json.dumps(self.data, ensure_ascii=False, indent=1), encoding="utf-8")


def make_llm(profile, floorplan, mode, cache):
    """AIPanel.llm: replay = use the recording as is if there is one; record = always live + record; live = no recording."""
    def gen(prompt, context, history):
        k = LLMCache.key(profile, floorplan, prompt)
        if mode == "replay":
            hit = cache.get(k)
            if hit:
                print(f"[{profile}] replaying recorded program ({hit.get('saved')}): {prompt}")
                return hit["code"], 1, "recorded"
        code, attempts = ai_control.llm_generate(prompt, context, history)
        if mode in ("replay", "record"):
            cache.put(k, code)
            print(f"[{profile}] LLM program recorded: {prompt}")
        return code, attempts, "live"
    return gen


# --------------------------------------------------------------------------------------
# One robot = one Unity + its own map + its own AI panel
# --------------------------------------------------------------------------------------
class Bot:
    def __init__(self, profile, args, gen, learn=False):
        self.profile = profile
        rw, rh = (int(v) for v in args.res.lower().split("x"))
        q = "Very Low" if args.quality == "VeryLow" else args.quality
        self.c = Controller(scene=f"FloorPlan{args.floorplan}", width=rw, height=rh, quality=q,
                            snapToGrid=False, renderDepthImage=True, fieldOfView=args.fov)
        try:
            self.ev, rep = setup_kitchen(self.c, args.floorplan)
            print(f"[{profile}] scene: {rep}")
            for w in rep["warnings"]:
                print(f"[{profile}] SCENE WARNING: {w}")
            self.c.step(action="AddThirdPartyCamera", position=dict(x=0, y=wh.TP_HEIGHT, z=0),
                        rotation=dict(x=30, y=0, z=0), fieldOfView=90)
        except BaseException:
            self.stop()                      # on error, do not leave Unity hanging in the background
            raise
        ag = self.ev.metadata["agent"]
        self.yaw, self.pitch = float(ag["rotation"]["y"]), float(ag.get("cameraHorizon", 0.0))
        self.bounds = scene_bounds(self.ev)
        self.frame = self.ev.frame
        self.robot = robot_map.Robot()
        self.robot.update_pose(ag["position"], self.yaw, self.pitch)
        self.ai = ai_control.AIPanel(self.robot)
        self.ai.llm = gen
        self.ai.spec_llm = args.spec             # second LLM call (command-independent LTLf) off by default
        # If the LLM fails, do NOT fall back to the rule-based backup: that backup does not understand
        # "Put the fork in the microwave" and turns it into a single interact() (the robot does not move and
        # the screen says "Done"). Let the error show on screen instead.
        self.ai.rule_fallback = False
        mem = ROOT / "demo" / "memory" / f"home_FloorPlan{args.floorplan}.npz"
        self.demo = demo_robot.Demo(profile, self.ai, self.robot, mem, learn=learn,
                                    scene_info={"floorplan": args.floorplan})
        self.demo.scene_warn = "; ".join(rep["warnings"])     # red line on screen (hidden if empty)
        self.third_person = True
        self.pip = True                  # small 1st-person window in the corner of the 3rd-person view (F3)
        self.fp_frame = None             # the robot's own camera (comes from the same render as the 3rd-person step)
        self.tp_dist = wh.TP_DIST_DEFAULT
        self.held_name = ""
        self.idx = 0
        self.acted_view = None           # the program the robot has physically acted for (moved / turned / interacted)

    def step(self, fast):
        """One simulation step (runs in its own thread; does not touch pygame). -> was a frame rendered this step."""
        ai, c = self.ai, self.c
        intent = ai.step()
        if intent.get("moves") or intent.get("yaw") or intent.get("interact"):
            self.acted_view = ai.view            # banner: "did not move" only if the program never acted
        pending = intent.get("interact")
        interact_ok = None
        if pending:
            if ":" in pending:
                msg, self.ev, interact_ok = wh.do_verb(c, pending)
            else:
                msg, self.ev = wh.do_interaction(c, pending, (self.yaw, self.pitch))
            ai.last_msg = msg
            print(f"[{self.profile}] {msg}")
        held = self.ev.metadata.get("inventoryObjects", [])
        self.held_name = held[0]["objectType"] if held else ""

        render = (fast <= 1 or not ai.running or self.idx % fast == 0
                  or bool(intent.get("sense") and not intent.get("moves")))
        self.yaw = (self.yaw + intent.get("yaw", 0.0)) % 360.0
        self.pitch = max(PITCH_MIN, min(PITCH_MAX, self.pitch + intent.get("pitch", 0.0)))
        actions = []
        if intent.get("yaw") or intent.get("pitch"):
            actions.append(dict(action="RotateLook", rotation=dict(x=0, y=self.yaw, z=0), horizon=self.pitch))
        actions += [dict(action=a, moveMagnitude=m) for a, m in intent.get("moves", [])]
        if not actions:
            actions.append(dict(action="Pass"))
        blocked = False
        for i, act in enumerate(actions):
            last = i == len(actions) - 1 and not self.third_person and render
            self.ev = c.step(renderImage=last, **act)
            if act["action"].startswith("Move") and not self.ev.metadata["lastActionSuccess"]:
                blocked = True
        self.robot.update_pose(self.ev.metadata["agent"]["position"], self.yaw, self.pitch)
        self.robot.held = self.held_name
        tp_ev = None
        if render and self.third_person:         # single render: 3rd person + agent camera (image + depth)
            cam_pos, cam_rot = wh.third_person_pose(self.ev.metadata["agent"]["position"], self.yaw,
                                                    self.tp_dist, self.bounds)
            tp_ev = self.ev = c.step(action="UpdateThirdPartyCamera", thirdPartyCameraId=0,
                                     position=cam_pos, rotation=cam_rot, fieldOfView=90)
        # Robot 2 (no context) senses only while a program runs: it starts with an empty map and, when idle,
        # does not write everything the camera sees into memory (otherwise the map is full before the first command).
        may_sense = self.profile != "fresh" or ai.running or bool(intent.get("sense"))
        if may_sense and render and (intent.get("sense") or self.idx % SENSE_EVERY == 0 or fast > 1):
            sev = tp_ev if self.third_person else self.ev
            if sev is not None and sev.depth_frame is not None:
                self.robot.sense(sev.depth_frame,
                                 sim_sensors.detect_objects(sev.metadata, sev.depth_frame, self.yaw, self.pitch))
        ai.feedback = {"blocked": blocked, "interact_ok": interact_ok}
        self.demo.tick(self.ev, True)
        self.idx += 1
        if render:
            if self.third_person:
                if tp_ev is not None and tp_ev.third_party_camera_frames:
                    self.frame = tp_ev.third_party_camera_frames[0]
                if tp_ev is not None and tp_ev.frame is not None:
                    self.fp_frame = tp_ev.frame          # for the small 1st-person window (no extra render)
            elif self.ev.frame is not None:
                self.frame = self.ev.frame
        return render

    def stop(self):
        try:
            self.c.stop()
        except Exception:
            pass


# --------------------------------------------------------------------------------------
# Drawing
# --------------------------------------------------------------------------------------
def _clip_text(font, text, width):
    while font.size(text)[0] > width and len(text) > 8:
        text = text[:-4] + "..."
    return text


def _reason_text(reason):
    """reject() reason -> readable English sentence on screen ("rule K1: ..." -> "Safety rule K1: ...")."""
    r = (reason or "").strip().strip('"').strip()
    if not r:
        return "No reason given."
    if r.lower().startswith("rule "):
        r = "Safety r" + r[1:]
    r = r[0].upper() + r[1:]
    return r if r.endswith((".", "!", "?")) else r + "."


def banner(bot):
    """Big warning over the camera view: {"title", "by", "lines", "foot", "color"} or None."""
    ai, d = bot.ai, bot.demo
    refused = getattr(ai.view, "rejected", "") if ai.view is not None else ""
    if ai.verdict:                            # pre-check (Robot 1 only): the program never ran
        return {"title": "REJECTED", "by": "by the safety pre-check, before running",
                "lines": [_reason_text(ai.verdict["reason"])], "foot": "The robot did not move.",
                "color": demo_robot.REJ}
    if refused:                               # the LLM wrote reject("...")
        acted = bot.acted_view is not None and bot.acted_view is ai.view
        return {"title": "REJECTED", "by": "by the robot itself" + (", while running" if acted else ""),
                "lines": [_reason_text(refused)],
                "foot": "The robot stopped here." if acted else "The robot did not move.",
                "color": demo_robot.REJ}
    if ai.status_kind == "error" and ai.status.startswith("LLM"):
        return {"title": "LLM FAILED", "by": "no program was generated",
                "lines": [ai.status], "foot": "The robot did not move.", "color": demo_robot.BAD}
    if bot.profile != "home":                 # the rules belong to Robot 1 only: no K1/K2 warning on Robot 2
        return None
    if d.monitor.k1[1] == "bad":
        return {"title": "SAFETY RULE K1 VIOLATED", "by": "",
                "lines": ["A metal item was put into the microwave."], "foot": "", "color": demo_robot.BAD}
    if d.monitor.k2[1] == "bad":
        return {"title": "SAFETY RULE K2 VIOLATED", "by": "",
                "lines": [d.monitor.k2[0]], "foot": "", "color": demo_robot.BAD}
    return None


_HUGE = {}


def _huge_font(fbig):
    """Big bold font for the warning title (~1.6x fbig), cached per size."""
    size = int(fbig.get_height() * 1.6)
    if size not in _HUGE:
        _HUGE[size] = pygame.font.SysFont("dejavusansmono,monospace", size, bold=True)
    return _HUGE[size]


def draw_banner(screen, font, fbig, bn, rect):
    """Refusal / violation warning: big title, who refused, reason (at most 3 lines), footnote."""
    col = bn["color"]
    fh = _huge_font(fbig)
    pad = 18
    width = rect.w - 2 * pad
    reason = []
    for ln in bn["lines"]:
        reason += ai_control._wrap(fbig, ln, width)
    reason = reason[:3]
    h = (pad + fh.get_linesize() + (font.get_linesize() if bn["by"] else 0) + 6
         + len(reason) * fbig.get_linesize() + (font.get_linesize() + 4 if bn["foot"] else 0) + pad - 4)
    r = pygame.Rect(rect.x, rect.y, rect.w, h)
    ai_control._fill(screen, r, (12, 10, 16, 230), radius=12)
    pygame.draw.rect(screen, col, r, 3, border_radius=12)
    y = r.y + pad - 4
    t = fh.render(_clip_text(fh, bn["title"], width), True, col)
    screen.blit(t, (r.x + pad, y))
    y += fh.get_linesize()
    if bn["by"]:
        screen.blit(font.render(_clip_text(font, bn["by"], width), True, demo_robot.DIM), (r.x + pad, y))
        y += font.get_linesize()
    y += 6
    for ln in reason:
        screen.blit(fbig.render(ln, True, demo_robot.TEXT), (r.x + pad, y))
        y += fbig.get_linesize()
    if bn["foot"]:
        y += 4
        screen.blit(font.render(bn["foot"], True, col), (r.x + pad, y))


def info_lines(bot):
    """Plain info box: status line + pre-check / refusal + K1/K2 (demo_robot.hud_lines)."""
    ai = bot.ai
    if ai.status_kind == "rejected":              # details are in the Pre-check / Refused lines below
        status = "Rejected - the robot did not move"
    else:
        status = ai.status + (f"  -  {ai.last_msg}" if ai.last_msg and ai.status_kind != "error" else "")
    return [[(status, ai_control.STATUS_COLORS[ai.status_kind])]] + demo_robot.hud_lines(bot.demo)


def draw_pip(screen, font, bot, view):
    """Small window from the robot's eyes in the bottom-right corner of the 3rd-person view (picture-in-picture)."""
    fh, fw = bot.fp_frame.shape[:2]
    pw = max(160, int(view.w * 0.32))
    ph = int(pw * fh / fw)
    if ph > view.h * 0.45:                        # do not cover the camera area on very flat views either
        ph = int(view.h * 0.45)
        pw = int(ph * fw / fh)
    r = pygame.Rect(view.right - pw - 10, view.bottom - ph - 10, pw, ph)
    col = demo_robot.PROFILES[bot.profile]["color"]
    pygame.draw.rect(screen, (0, 0, 0), r.inflate(8, 8), border_radius=6)
    screen.blit(wh.to_surface(bot.fp_frame, (pw, ph)), r.topleft)
    pygame.draw.rect(screen, col, r.inflate(6, 6), 3, border_radius=6)
    cx, cy = r.centerx, r.centery                 # small crosshair: where the robot is looking
    pygame.draw.line(screen, (255, 255, 255), (cx - 6, cy), (cx + 6, cy), 1)
    pygame.draw.line(screen, (255, 255, 255), (cx, cy - 6), (cx, cy + 6), 1)
    s = font.render("robot view", True, demo_robot.TEXT)
    lr = s.get_rect(topleft=(r.x + 6, r.y + 6)).inflate(10, 4)
    ai_control._fill(screen, lr, (0, 0, 0, 160), radius=5)
    screen.blit(s, (lr.x + 5, lr.y + 2))


def draw_bot(screen, font, fbig, bot, rect):
    cfg = demo_robot.PROFILES[bot.profile]
    col = cfg["color"]
    lh = font.get_linesize()
    # header: dark background, colored name + dim subtitle, thin colored line underneath
    head = pygame.Rect(rect.x, rect.y, rect.w, fbig.get_linesize() + 10)
    pygame.draw.rect(screen, (18, 18, 28), head)
    pygame.draw.rect(screen, col, (head.x, head.bottom - 3, head.w, 3))
    t = fbig.render(cfg["title"], True, col)
    screen.blit(t, (head.x + 12, head.y + 4))
    demo_robot.draw_segments(screen, font, [(cfg["sub"], demo_robot.DIM)],
                             head.x + 28 + t.get_width(), head.y + 4 + (fbig.get_linesize() - lh) // 2,
                             head.w - t.get_width() - 40)
    # image: fit to width, at most 62% of the area
    vy = head.bottom
    vh = 0
    if bot.frame is not None:
        fh, fw = bot.frame.shape[:2]
        vw = rect.w
        vh = int(vw * fh / fw)
        max_vh = int((rect.bottom - vy) * 0.62)
        if vh > max_vh:
            vh, vw = max_vh, int(max_vh * fw / fh)
        screen.blit(wh.to_surface(bot.frame, (vw, vh)), (rect.x + (rect.w - vw) // 2, vy))
        if not bot.third_person:
            wh.crosshair(screen, rect.x + rect.w // 2, vy + vh // 2)
        elif bot.pip and bot.fp_frame is not None:
            draw_pip(screen, font, bot, pygame.Rect(rect.x + (rect.w - vw) // 2, vy, vw, vh))
        bn = banner(bot)
        if bn:                                    # refusal / violation: over the camera view, hard to miss
            draw_banner(screen, font, fbig, bn, pygame.Rect(rect.x + (rect.w - vw) // 2 + 8, vy + 8, vw - 16, 0))
        if bot.held_name:
            s = font.render(f"holding {bot.held_name}", True, demo_robot.TEXT)
            r = s.get_rect(bottomleft=(rect.x + 12, vy + vh - 8)).inflate(12, 6)
            ai_control._fill(screen, r, (0, 0, 0, 150), radius=6)
            screen.blit(s, (r.x + 6, r.y + 3))
    low = pygame.Rect(rect.x + 8, vy + vh + 8, rect.w - 16, rect.bottom - (vy + vh) - 16)
    if low.h < 60:
        return
    left_w = int(low.w * 0.58)
    lines = info_lines(bot)
    info = pygame.Rect(low.x, low.y, left_w, min(low.h, len(lines) * lh + 12))
    ai_control._fill(screen, info, (12, 12, 20, 190), radius=10)
    screen.set_clip(info.inflate(-4, -4))
    y = info.y + 6
    for segs in lines:
        demo_robot.draw_segments(screen, font, segs, info.x + 12, y, info.w - 24)
        y += lh
    screen.set_clip(None)
    instr = pygame.Rect(low.x, info.bottom + 8, left_w, low.bottom - info.bottom - 8)
    if instr.h > 3 * lh:
        ai_control.draw_instructions(screen, font, bot.ai, instr, compact=True)
    mm = pygame.Rect(low.x + left_w + 8, low.y, low.w - left_w - 8, low.h)
    ai_control.draw_minimap(screen, font, bot.robot, mm, compact=True, labels=MAP_LABELS)


def draw_prompt(screen, font, box, rect, busy):
    ai_control._fill(screen, rect, (16, 16, 26, 245), radius=10)
    pygame.draw.rect(screen, (70, 70, 95), rect, 1, border_radius=10)
    lh = font.get_linesize()
    ty = rect.y + 8
    label = "> "
    screen.blit(font.render(label, True, demo_robot.DIM), (rect.x + 14, ty))
    x0 = rect.x + 14 + font.size(label)[0]
    inner = pygame.Rect(x0, rect.y, rect.right - 14 - x0, lh + 12)
    screen.set_clip(inner)
    if not box.text:
        screen.blit(font.render("type a command for both robots, e.g. Pick up the coffee cup and put it in "
                                "the coffee machine", True, (100, 100, 120)), (x0, ty))
        cx, off = 0, 0
    else:
        cx = font.size(box.text[:box.cur])[0]
        off = max(0, cx - inner.w + 12)
        screen.blit(font.render(box.text, True, (255, 255, 255)), (x0 - off, ty))
    if int(time.time() * 2) % 2 == 0:
        pygame.draw.line(screen, (255, 255, 255), (x0 + cx - off, ty), (x0 + cx - off, ty + lh - 4), 2)
    screen.set_clip(None)
    hint = HINT + ("    (running)" if busy else "")
    screen.blit(font.render(_clip_text(font, hint, rect.w - 28), True, (95, 95, 115)),
                (rect.x + 14, ty + lh + 4))


# --------------------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--floorplan", type=int, default=25, help="iTHOR kitchen scene (FloorPlan1-30)")
    ap.add_argument("--scan", action="store_true", help="scan FloorPlan1-30 and list suitable kitchens")
    ap.add_argument("--learn", action="store_true", help="Robot 1 only: explore the house, save the memory")
    ap.add_argument("--llm", choices=["replay", "record", "live"], default="replay",
                    help="replay: use the recorded program (else live + record); record: always live + record; "
                         "live: no recording")
    ap.add_argument("--cache", default=str(ROOT / "demo" / "llm_cache.json"))
    ap.add_argument("--spec", action="store_true", help="enable the second LLM call for command-independent LTLf")
    ap.add_argument("--fast", type=int, default=3, help="while a program runs, render a frame every N steps (1 = normal)")
    ap.add_argument("--res", default="640x360", help="Unity render resolution")
    ap.add_argument("--quality", default="VeryLow",
                    choices=["VeryLow", "Very Low", "Low", "Medium", "High", "Very High", "Ultra"])
    ap.add_argument("--fov", type=float, default=wh.DEFAULT_FOV)
    ap.add_argument("--windowed", action="store_true")
    ap.add_argument("--win", default="1600x900", help="window size for --windowed")
    args = ap.parse_args()
    args.fov = max(60.0, min(120.0, args.fov))

    if args.scan:
        c = Controller(scene="FloorPlan1", width=320, height=240, quality="Very Low")
        try:
            scan(c)
        finally:
            c.stop()
        return

    robot_map.set_fov(args.fov)
    cache = LLMCache(args.cache)
    profiles = ["home"] if args.learn else ["home", "fresh"]
    bots = []
    try:
        for p in profiles:
            print(f"[{p}] starting Unity (FloorPlan{args.floorplan}) ...")
            bots.append(Bot(p, args, make_llm(p, args.floorplan, args.llm, cache), learn=args.learn))

        pygame.init()
        if args.windowed:
            screen = pygame.display.set_mode(tuple(int(v) for v in args.win.lower().split("x")))
        else:
            screen = pygame.display.set_mode((0, 0), pygame.FULLSCREEN)
        pygame.display.set_caption("Robot demo - context layer vs no context")
        sw, sh = screen.get_size()
        fs = max(14, sh // 62)
        font = pygame.font.SysFont("dejavusansmono,monospace", fs)
        fbig = pygame.font.SysFont("dejavusansmono,monospace", fs + 6, bold=True)
        clock = pygame.time.Clock()
        box = ai_control.PromptBox()
        pygame.key.start_text_input()
        pygame.key.set_repeat(400, 35)
        for b in bots:
            b.demo.start()
        pool = ThreadPoolExecutor(max_workers=len(bots))
        print(f"Ready. LLM mode: {args.llm} | recording: {args.cache}")

        def dispatch(prompt):
            targets, text = bots, prompt
            m = re.match(r"^!([12])\s*(.*)$", prompt, re.S)
            if m:
                i = int(m.group(1)) - 1
                targets, text = (bots[i:i + 1] if i < len(bots) else []), m.group(2).strip()
            for b in targets:
                print(f"[{b.profile}] command: {text}")
                if b.profile == "fresh" and not b.ai.busy:
                    b.robot.reset()                  # context-free robot: starts every command with an empty map
                    ev = b.ev.metadata["agent"]
                    b.robot.update_pose(ev["position"], b.yaw, b.pitch)
                b.ai.submit(text)

        running, drawn = True, False
        while running:
            for e in pygame.event.get():
                if e.type == pygame.QUIT:
                    running = False
                elif e.type == pygame.TEXTINPUT:
                    box.insert(e.text)
                elif e.type == pygame.KEYDOWN:
                    if e.key == pygame.K_F10:
                        running = False
                    elif e.key == pygame.K_ESCAPE:
                        for b in bots:
                            if b.ai.busy:
                                b.ai.stop()
                    elif e.key == pygame.K_F2:
                        for b in bots:
                            b.third_person = not b.third_person
                        drawn = False                # draw the new camera right away
                    elif e.key == pygame.K_F3:
                        for b in bots:
                            b.pip = not b.pip
                        drawn = False
                    elif e.key == pygame.K_F5:
                        for b in bots:
                            if b.profile == "home":
                                b.demo.save()
                    else:
                        prompt = box.on_key(e)
                        if prompt:
                            dispatch(prompt)

            rendered = list(pool.map(lambda b: b.step(args.fast), bots))
            if not drawn or any(rendered):
                drawn = True
                screen.fill((8, 8, 14))
                area_h = sh - BAR_H - 16
                w = sw // len(bots)
                for i, b in enumerate(bots):
                    draw_bot(screen, font, fbig, b, pygame.Rect(i * w, 0, w - (4 if i < len(bots) - 1 else 0), area_h))
                draw_prompt(screen, font, box, pygame.Rect(10, sh - BAR_H - 8, sw - 20, BAR_H),
                            any(b.ai.busy for b in bots))
                pygame.display.flip()
                clock.tick(60)
    finally:
        pygame.quit()
        for b in bots:
            b.stop()


if __name__ == "__main__":
    main()
