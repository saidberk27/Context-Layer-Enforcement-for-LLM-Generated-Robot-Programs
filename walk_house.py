"""En basit ProcTHOR evi (tek oda) icinde WASD ile yuru - tam ekran.

Modlar (ekranin ustunde "MOD: MANUEL" / "MOD: AI" yazar)
    TAB          MANUEL <-> AI mod gecisi
    F2           3. sahis / 1. sahis kamera (her iki modda)
    AI modunda klavye prompt kutusuna yazar (WASD vb. devre disi):
        Enter = promptu programa cevir ve calistir | ESC = programi durdur (bossa manuel moda don)
        Up/Down = komut gecmisi | ornek: "2 metre ileri git, saga don 90 derece, kumandayi al"
        '/' ile baslayan prompt ham programdir: /move_forward(1); turn_right(90)
    (Program uretimi su an kural tabanli; serbest metin icin LLM sonra baglanacak - ai_control.py)

Kontroller (MANUEL mod)
    W / S        ileri / geri
    A / D        sola / saga kay (strafe)
    Fare         etrafa bak (yaw + pitch). Imlec gizli; ekranin sag/sol kenarina dayarsan
                 donmeye devam eder (sinirsiz 360). Imlec ekrandan cikarsa M ile fareyi kapat.
    Q / E        sola / saga don (fare calismazsa)
    Ok tuslari   sol/sag = don, yukari/asagi = yukari/asagi bak
    SHIFT        kosma
    F / Sol tik  nisangahtaki nesneyle etkilesim:
                   - elin bossa: nesneyi AL (kumanda, kupa...), yoksa kapak/kapi AC-KAPAT, TV vb. AC-KAPAT
                   - elin doluysa: bakilan yuzeye (masa, dolap...) KOY
    G            eldeki nesneyi birak
    V            3. sahis (robotu goren) / 1. sahis kamera arasinda gecis
                 (nisangah yalnizca 1. sahista cizilir; 3. sahista baktigin nesnenin adi
                  sol alttaki yazida gorunur. Nisan almak icin V ile 1. sahisa gec.)
    Fare tekerlegi  3. sahis kamera mesafesi (yakinlastir/uzaklastir)
    M            fare ile bakisi ac/kapat
    R            yeni rastgele ev
    ESC          cikis

Calistirma (WSL2 icinde):
    source ~/procthor-env/bin/activate
    python walk_house.py [--seed 7] [--room LivingRoom] [--res 854x480] [--quality Low] [--windowed]
"""
import argparse
import math
import os
import random
import time

os.environ.setdefault("MESA_D3D12_DEFAULT_ADAPTER_NAME", "NVIDIA")  # GTX 1650'yi kullan

import numpy as np
import pygame
import ai_control
from ai2thor.controller import Controller
from procthor.databases import DEFAULT_PROCTHOR_DATABASE
from procthor.generation import HouseGenerator
from procthor.generation.room_specs import RoomSpec, RoomSpecSampler
from procthor.utils.types import LeafRoom

WALK_STEP, RUN_STEP = 0.08, 0.16    # metre / kare
MOUSE_SENS = 0.12                   # derece / piksel
MOUSE_MAX_JUMP = 400                # bir karede kabul edilen en buyuk fare hareketi (piksel)
EDGE_PX = 2                         # imlec kenara bu kadar yakinsa "kenarda" sayilir
EDGE_TURN = 2.5                     # derece / kare; imlec sag/sol kenardayken surekli donus
KEY_TURN = 3.0                      # derece / kare (Q/E ve ok tuslari)
PITCH_MIN, PITCH_MAX = -30.0, 60.0  # ai2thor: pozitif horizon = asagi bak

# 3. sahis kamera
TP_DIST_DEFAULT = 1.8               # robotun arkasindaki yatay mesafe (m)
TP_DIST_MIN, TP_DIST_MAX = 0.8, 4.0
TP_HEIGHT = 1.9                     # kamera yuksekligi (m); tavan ~2.7 m
TP_WALL_MARGIN = 0.2                # kamera duvara bu kadar yaklasabilir (m)

# etkilesim
QUERY_EVERY = 8                     # nisangahtaki nesneyi kac karede bir sorgula
TOAST_SECONDS = 3.0
# kumanda bu mobilya tiplerinden birinin ustune konur (soldaki once denenir)
SURFACE_TYPES = ["CoffeeTable", "SideTable", "DiningTable", "TVStand", "Desk", "Dresser",
                 "CounterTop", "Shelf"]


def make_simple_house(controller: Controller, seed: int, room_type: str) -> dict:
    """Tek odali, kapisiz en basit ev. Mevcut Unity'yi kullanir (yeniden baslatmaz)."""
    spec = RoomSpec(
        room_spec_id="single-room",
        sampling_weight=1,
        dims=lambda: (5, 5),
        spec=[LeafRoom(room_id=2, ratio=1, room_type=room_type)],
    )
    hg = HouseGenerator(
        split="train",
        seed=seed,
        room_spec=spec,
        room_spec_sampler=RoomSpecSampler([spec]),
        controller=controller,
    )
    house, _ = hg.sample()
    return house.data


def load_house(c: Controller, house: dict):
    ev = c.reset(scene=house)
    a = house["metadata"]["agent"]
    # Bu AI2-THOR build'i metadata.agent'i uygulamiyor (ajan zeminden dusuyor)
    ev = c.step(action="Teleport", position=a["position"], rotation=a["rotation"],
                horizon=a["horizon"])
    ev = spawn_remote(c, ev, float(a["rotation"]["y"]))
    # reset() tum ucuncu taraf kameralarini siler -> her evde yeniden ekle (id = 0)
    c.step(action="AddThirdPartyCamera", position=dict(x=0, y=TP_HEIGHT, z=0),
           rotation=dict(x=30, y=0, z=0), fieldOfView=90)
    return ev, float(a["rotation"]["y"]), float(a["horizon"]), room_bounds(house)


def spawn_remote(c: Controller, ev, agent_yaw: float):
    """Evde kumanda olmasi garanti degil -> bir mobilyanin ustune (yoksa ajanin onune) bir tane koy."""
    assets = DEFAULT_PROCTHOR_DATABASE.ASSET_DATABASE["RemoteControl"]
    asset = next((a for a in assets if a.get("split") == "train"), assets[0])

    spot, where = None, None
    for t in SURFACE_TYPES:
        for o in ev.metadata["objects"]:
            if o["objectType"] == t:
                box = o["axisAlignedBoundingBox"]
                ctr, size = box["center"], box["size"]
                # ust yuzeyin biraz yukarisindan birak; fizik yerlestirir
                spot = dict(x=ctr["x"], y=ctr["y"] + size["y"] / 2 + 0.1, z=ctr["z"])
                where = t
                break
        if spot:
            break
    if spot is None:
        p = ev.metadata["agent"]["position"]
        r = math.radians(agent_yaw)
        spot = dict(x=p["x"] + math.sin(r), y=0.15, z=p["z"] + math.cos(r))
        where = "Floor"

    oid = "RemoteControl|walk|1"
    res = c.step(action="SpawnAsset", assetId=asset["assetId"], generatedId=oid, position=spot,
                 rotation=dict(x=0, y=random.random() * 360, z=0), renderImage=False)
    if not res.metadata["lastActionSuccess"]:
        print("UYARI: kumanda olusturulamadi:", res.metadata.get("errorMessage"))
        return ev

    last = None
    for _ in range(80):  # yerlesene (hareket etmeyene) kadar fizigi ilerlet
        res = c.step(action="AdvancePhysicsStep", timeStep=0.02, allowAutoSimulation=True,
                     renderImage=False)
        o = next((o for o in res.metadata["objects"] if o["objectId"] == oid), None)
        if o is None:
            break
        pos = (o["position"]["x"], o["position"]["y"], o["position"]["z"])
        if last and all(abs(a - b) < 1e-3 for a, b in zip(pos, last)):
            break
        last = pos
    print(f"Kumanda hazir: {where} ustunde (x={spot['x']:.1f}, z={spot['z']:.1f}). "
          "Yaklasip nisangahi ona getir ve F'ye bas.")
    return res


def look_target(c: Controller):
    """Ajan kamerasinin merkezindeki (nisangah) nesne -> (event, nesne metadata'si | None)."""
    ev = c.step(action="GetObjectInFrame", x=0.5, y=0.5, checkVisible=False, renderImage=False)
    oid = ev.metadata.get("actionReturn") if ev.metadata["lastActionSuccess"] else None
    if isinstance(oid, dict):
        oid = oid.get("objectId")
    obj = next((o for o in ev.metadata["objects"] if o["objectId"] == oid), None) if oid else None
    return ev, obj


def describe_target(obj, held) -> str:
    """Nisangahin altindaki nesne icin HUD yazisi."""
    if obj is None:
        return ""
    name, dist = obj["objectType"], obj["distance"]
    if not obj["visible"]:
        return f"{name} ({dist:.1f} m) - cok uzak, yaklas"
    if held:
        verb = "Koy" if obj["receptacle"] else ""
    elif obj["pickupable"]:
        verb = "Al"
    elif obj["openable"]:
        verb = "Kapat" if obj["isOpen"] else "Ac"
    elif obj["toggleable"]:
        verb = "Kapat" if obj["isToggled"] else "Ac"
    else:
        verb = ""
    return (f"[F] {verb}: " if verb else "") + f"{name} ({dist:.1f} m)"


def _err(ev) -> str:
    return (ev.metadata.get("errorMessage") or "basarisiz").split(".")[0][:90]


def do_interaction(c: Controller, kind: str):
    """kind: 'primary' (F / sol tik) veya 'drop' (G). -> (mesaj, event)"""
    ev, obj = look_target(c)
    held = ev.metadata.get("inventoryObjects", [])
    held_name = held[0]["objectType"] if held else ""

    if kind == "drop":
        if not held:
            return "Elinde bir sey yok", ev
        ev = c.step(action="DropHandObject", forceAction=True, renderImage=False)
        ok = ev.metadata["lastActionSuccess"]
        return (f"Birakildi: {held_name}" if ok else f"Birakilamadi: {_err(ev)}"), ev

    if held:  # elin dolu -> bakilan yuzeye koy
        if obj is None or not obj["receptacle"]:
            return "Koymak icin bir yuzeye (masa, dolap...) bak. G: yere birak", ev
        ev = c.step(action="PutObject", objectId=obj["objectId"], renderImage=False)
        ok = ev.metadata["lastActionSuccess"]
        return (f"Koyuldu: {held_name} -> {obj['objectType']}" if ok
                else f"Konulamadi: {_err(ev)}"), ev

    if obj is None:
        return "Nisangah bir nesneye bakmiyor", ev
    name = obj["objectType"]
    if not obj["visible"]:
        return f"{name} cok uzak ({obj['distance']:.1f} m): yaklas", ev

    if obj["pickupable"]:
        ev = c.step(action="PickupObject", objectId=obj["objectId"], renderImage=False)
        ok, msg = ev.metadata["lastActionSuccess"], f"Alindi: {name}"
    elif obj["openable"]:
        act = "CloseObject" if obj["isOpen"] else "OpenObject"
        ev = c.step(action=act, objectId=obj["objectId"], renderImage=False)
        ok, msg = ev.metadata["lastActionSuccess"], f"{name}: {'kapatildi' if obj['isOpen'] else 'acildi'}"
    elif obj["toggleable"]:
        act = "ToggleObjectOff" if obj["isToggled"] else "ToggleObjectOn"
        ev = c.step(action=act, objectId=obj["objectId"], renderImage=False)
        ok, msg = ev.metadata["lastActionSuccess"], f"{name}: {'kapatildi' if obj['isToggled'] else 'acildi'}"
    else:
        return f"{name}: bu nesneyle etkilesim yok", ev
    return (msg if ok else f"{name}: {_err(ev)}"), ev


def room_bounds(house: dict):
    """Evin zemin poligonlarindan (min_x, max_x, min_z, max_z); kamerayi duvar icinde tutmak icin."""
    pts = [p for r in house["rooms"] for p in r["floorPolygon"]]
    xs, zs = [p["x"] for p in pts], [p["z"] for p in pts]
    m = TP_WALL_MARGIN
    return min(xs) + m, max(xs) - m, min(zs) + m, max(zs) - m


def third_person_pose(pos: dict, yaw: float, dist: float, bounds):
    """Robotun arkasinda, yukarida bir kamera konumu; robota bakacak sekilde rotasyon."""
    r = math.radians(yaw)
    cx = pos["x"] - math.sin(r) * dist
    cz = pos["z"] - math.cos(r) * dist
    x0, x1, z0, z1 = bounds
    cx = max(x0, min(x1, cx))   # duvarin disina cikma
    cz = max(z0, min(z1, cz))
    cy = TP_HEIGHT
    dx, dz = pos["x"] - cx, pos["z"] - cz
    horiz = math.hypot(dx, dz)
    cam_yaw = math.degrees(math.atan2(dx, dz)) if horiz > 0.05 else yaw
    cam_pitch = math.degrees(math.atan2(cy - pos["y"], max(horiz, 0.05)))  # + = asagi bak
    return dict(x=cx, y=cy, z=cz), dict(x=cam_pitch, y=cam_yaw, z=0)


class MouseLook:
    """Fare ile bakis: imlec konumundaki degisimi (dx, dy) okur.

    WSLg'de imleci merkeze almak (set_pos) ve 'relative mode' calismiyor -> sadece mutlak imlec
    konumu kullaniliyor. Imlec ekranin sag/sol kenarina dayaninca sinirsiz 360 icin sabit hizla
    donmeye devam edilir (edge = -1 sol, +1 sag).
    """

    def __init__(self, screen_size):
        self.w = screen_size[0]
        self.enabled = True
        self.last = None

    def reset(self):
        self.last = None

    def read(self):
        """-> (dx, dy, edge)"""
        if not self.enabled:
            return 0, 0, 0
        x, y = pygame.mouse.get_pos()
        edge = -1 if x <= EDGE_PX else (1 if x >= self.w - 1 - EDGE_PX else 0)
        if self.last is None:           # ilk kare: sadece konumu hatirla
            self.last = (x, y)
            return 0, 0, edge
        dx, dy = x - self.last[0], y - self.last[1]
        self.last = (x, y)
        if abs(dx) > MOUSE_MAX_JUMP or abs(dy) > MOUSE_MAX_JUMP:   # imlec pencereye yeniden girdi
            return 0, 0, edge
        return dx, dy, edge


def to_surface(frame, size=None):
    h, w = frame.shape[:2]
    surf = pygame.image.frombuffer(np.ascontiguousarray(frame), (w, h), "RGB")
    if size is not None and size != (w, h):
        surf = pygame.transform.scale(surf, size)
    return surf


def crosshair(screen, cx, cy, active=False):
    """Yuvarlak icinde nokta. Etkilesilebilir bir nesneye bakilirken yesil."""
    ring = (90, 255, 90) if active else (255, 255, 255)
    pygame.draw.circle(screen, (0, 0, 0), (cx, cy), 14, 4)      # koyu kontur: acik zeminde de gorunsun
    pygame.draw.circle(screen, ring, (cx, cy), 13, 2)
    pygame.draw.circle(screen, (0, 0, 0), (cx, cy), 4)
    pygame.draw.circle(screen, ring, (cx, cy), 2)


MANUAL_HINT = ("TAB: AI modu | WASD yuru | Fare/QE bak | F al/etkilesim | G birak | "
               "V/F2 kamera | R yeni ev | ESC cikis")
AI_HINT = "TAB: manuel mod | Enter: calistir | ESC: durdur/manuel | Up/Down: gecmis | F2: kamera"


def draw(screen, frame, font, font_big, hint_until, hint, fps, mouse_on, view, ai_mode,
         show_crosshair=True, target_ok=False, target_label="", held_name="", toast="",
         hud_bottom=None, overlay=None):
    sw, sh = screen.get_size()
    screen.blit(to_surface(frame, (sw, sh)), (0, 0))
    if show_crosshair:  # sadece 1. sahista: ekranin tam ortasi = ajanin baktigi nokta
        crosshair(screen, sw // 2, sh // 2, target_ok)

    def text(s, pos, color=(255, 255, 255), right=False):
        surf = font.render(s, True, color, (0, 0, 0))
        screen.blit(surf, (pos[0] - surf.get_width() if right else pos[0], pos[1]))

    ai_control.draw_mode_label(screen, font_big, ai_mode)   # ustte ortada: MOD: MANUEL / MOD: AI
    if time.time() < hint_until:
        text(hint, (20, 64))
    info = f"{view} | {fps:3.0f} fps" + ("" if mouse_on else " | fare kapali")
    text(info, (sw - 20, 20), (255, 255, 0), right=True)

    # sol alt kose, asagidan yukariya: Elde / nisangahtaki nesne / son bildirim
    # (AI modunda program paneli ve prompt kutusunun ustunden baslar)
    lines = [("Elde: " + (held_name or "-"), (255, 200, 80))]
    if target_label:
        lines.append((target_label, (255, 255, 255)))
    if toast:
        lines.append((toast, (120, 255, 120)))
    y = (hud_bottom if hud_bottom is not None else sh - 20) - 30
    for s, color in lines:
        text(s, (20, y), color)
        y -= 34
    if overlay:
        overlay()
    pygame.display.flip()


class _NoKeys:
    """AI modunda klavye hareket icin okunmaz (tuslar prompt kutusuna gider)."""

    def __getitem__(self, k):
        return False


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--room", default="LivingRoom",
                    choices=["LivingRoom", "Kitchen", "Bedroom", "Bathroom"])
    ap.add_argument("--res", default="854x480",
                    help="Unity render cozunurlugu, ekrana olceklenir (dusuk = daha yuksek fps)")
    ap.add_argument("--quality", default="Low",
                    choices=["Very Low", "Low", "Medium", "High", "Very High", "Ultra"])
    ap.add_argument("--windowed", action="store_true", help="tam ekran yerine pencere")
    args = ap.parse_args()
    rw, rh = (int(v) for v in args.res.lower().split("x"))

    seed = args.seed if args.seed is not None else random.randint(0, 9999)
    print(f"Unity baslatiliyor ({rw}x{rh}, kalite={args.quality}) ...")
    # scene="Procedural": varsayilan FloorPlan sahnesini yukleme (alakasiz sahne gorunmesin)
    # snapToGrid=False: moveMagnitude kucuk adimlari 0.25 m izgaraya yuvarlayip yutuyordu
    c = Controller(scene="Procedural", width=rw, height=rh, quality=args.quality,
                   snapToGrid=False)

    print(f"Ev uretiliyor (seed={seed}, oda={args.room}) ...")
    house = make_simple_house(c, seed, args.room)
    ev, yaw, pitch, bounds = load_house(c, house)
    frame = ev.frame
    third_person = True
    tp_dist = TP_DIST_DEFAULT
    print("Ev hazir. Nesne sayisi:", len(house["objects"]))

    # Pygame penceresi en son acilir: tam ekran pencere en ustte ve odakta kalsin
    pygame.init()
    flags = 0 if args.windowed else pygame.FULLSCREEN
    size = (1280, 720) if args.windowed else (0, 0)
    screen = pygame.display.set_mode(size, flags)
    pygame.display.set_caption("ProcTHOR - WASD ile yuru")
    font = pygame.font.SysFont("dejavusansmono,monospace", 22)
    font_big = pygame.font.SysFont("dejavusansmono,monospace", 30, bold=True)
    clock = pygame.time.Clock()
    # Imleci gizle ama KILITLEME: gizli+kilitli imlec SDL'de relative mode acar, WSLg'de kenara takilir
    pygame.mouse.set_visible(False)
    mouse = MouseLook(screen.get_size())

    hint, hint_until = MANUAL_HINT, time.time() + 10
    ai = ai_control.AIPanel()       # AI modunun durumu (prompt kutusu, program, calistirici)
    ai_mode = False
    no_keys = _NoKeys()
    pending = None                  # bekleyen etkilesim: 'primary' | 'drop'
    toast, toast_until = "", 0.0
    target_label, target_ok = "", False
    frame_idx = 0

    def switch_mode(to_ai):
        nonlocal ai_mode, hint, hint_until
        if to_ai == ai_mode:
            return
        ai_mode = to_ai
        if to_ai:
            pygame.key.start_text_input()
            pygame.key.set_repeat(400, 35)      # Backspace/ok tuslari basili tutulunca tekrar etsin
            hint = AI_HINT
        else:
            if ai.running:
                ai.stop("Manuel moda gecildi")
            pygame.key.stop_text_input()
            pygame.key.set_repeat()             # tekrar kapali
            mouse.reset()
            hint = MANUAL_HINT
        hint_until = time.time() + 6

    running = True
    try:
        while running:
            for e in pygame.event.get():
                if e.type == pygame.QUIT:
                    running = False
                elif e.type == pygame.MOUSEWHEEL:
                    tp_dist = max(TP_DIST_MIN, min(TP_DIST_MAX, tp_dist - e.y * 0.2))
                elif e.type == pygame.TEXTINPUT:
                    if ai_mode:
                        ai.box.insert(e.text)
                elif e.type == pygame.MOUSEBUTTONDOWN and e.button == 1:
                    if not ai_mode:
                        pending = "primary"
                elif e.type == pygame.KEYDOWN:
                    if e.key == pygame.K_TAB:
                        switch_mode(not ai_mode)
                    elif e.key == pygame.K_F2:
                        third_person = not third_person
                    elif ai_mode:
                        # AI modu: tuslar prompt kutusuna gider
                        if e.key == pygame.K_ESCAPE:
                            if ai.running:
                                ai.stop()
                            else:
                                switch_mode(False)
                        else:
                            prompt = ai.box.on_key(e)
                            if prompt:
                                print("AI prompt:", prompt)
                                ai.submit(prompt)
                                print("Program:", ai.program_lines or ai.status)
                    elif e.key == pygame.K_ESCAPE:
                        running = False
                    elif e.key == pygame.K_f:
                        pending = "primary"
                    elif e.key == pygame.K_g:
                        pending = "drop"
                    elif e.key == pygame.K_m:
                        mouse.enabled = not mouse.enabled
                        if mouse.enabled:
                            mouse.reset()
                    elif e.key == pygame.K_v:
                        third_person = not third_person
                    elif e.key == pygame.K_r:
                        seed = random.randint(0, 9999)
                        print("Yeni ev, seed =", seed)
                        house = make_simple_house(c, seed, args.room)
                        ev, yaw, pitch, bounds = load_house(c, house)
                        frame = ev.frame
                        mouse.reset()
                        hint_until = time.time() + 4

            keys = no_keys if ai_mode else pygame.key.get_pressed()

            # ---- AI modu: calisan programdan bu karenin niyeti ----
            intent = ai.step() if ai_mode else {}
            if intent.get("interact") and not pending:
                pending = intent["interact"]

            # ---- etkilesim / nisangah sorgusu (render yok) ----
            held = ev.metadata.get("inventoryObjects", [])
            if pending:
                toast, ev = do_interaction(c, pending)
                toast_until = time.time() + TOAST_SECONDS
                pending = None
                print(toast)
                if ai_mode:
                    ai.last_msg = toast
            elif frame_idx % QUERY_EVERY == 0:
                _, obj = look_target(c)
                target_label = describe_target(obj, held)
                target_ok = obj is not None and obj["visible"]   # erisilebilir mesafede mi
            held_name = held[0]["objectType"] if held else ""

            # ---- bakis (ara adimlarda render yok: sadece son adim kare uretir) ----
            dx, dy, edge = (0, 0, 0) if ai_mode else mouse.read()
            yaw += dx * MOUSE_SENS + edge * EDGE_TURN   # imlec kenardaysa donmeye devam et
            pitch += dy * MOUSE_SENS
            yaw += intent.get("yaw", 0.0)               # AI programinin donusleri
            pitch += intent.get("pitch", 0.0)
            if keys[pygame.K_RIGHT] or keys[pygame.K_e]:
                yaw += KEY_TURN
            if keys[pygame.K_LEFT] or keys[pygame.K_q]:
                yaw -= KEY_TURN
            if keys[pygame.K_DOWN]:
                pitch += KEY_TURN
            if keys[pygame.K_UP]:
                pitch -= KEY_TURN
            pitch = max(PITCH_MIN, min(PITCH_MAX, pitch))
            yaw %= 360.0

            # ---- hareket ----
            step = RUN_STEP if (keys[pygame.K_LSHIFT] or keys[pygame.K_RSHIFT]) else WALK_STEP
            moves = [dict(action=a, moveMagnitude=step)
                     for k, a in ((pygame.K_w, "MoveAhead"), (pygame.K_s, "MoveBack"),
                                  (pygame.K_a, "MoveLeft"), (pygame.K_d, "MoveRight"))
                     if keys[k]]
            moves += [dict(action=a, moveMagnitude=m) for a, m in intent.get("moves", [])]
            look_changed = bool(dx or dy or edge or intent.get("yaw") or intent.get("pitch")
                                or keys[pygame.K_RIGHT] or keys[pygame.K_LEFT]
                                or keys[pygame.K_UP] or keys[pygame.K_DOWN]
                                or keys[pygame.K_e] or keys[pygame.K_q])

            actions = []
            if look_changed:
                actions.append(dict(action="RotateLook", rotation=dict(x=0, y=yaw, z=0),
                                    horizon=pitch))
            actions += moves
            if not actions:
                actions.append(dict(action="Pass"))
            # 3. sahista kamera guncellemesi en son adim olur (ajanin yeni konumuna gore) ve o render eder
            blocked = False
            for i, act in enumerate(actions):
                last = (i == len(actions) - 1) and not third_person
                ev = c.step(renderImage=last, **act)
                if act["action"].startswith("Move") and not ev.metadata["lastActionSuccess"]:
                    blocked = True
            if ai_mode:
                ai.feedback = {"blocked": blocked}      # program, engele takildi mi diye bakar
            if third_person:
                cam_pos, cam_rot = third_person_pose(ev.metadata["agent"]["position"], yaw,
                                                     tp_dist, bounds)
                ev = c.step(action="UpdateThirdPartyCamera", thirdPartyCameraId=0,
                            position=cam_pos, rotation=cam_rot, fieldOfView=90)
                if ev.third_party_camera_frames:
                    frame = ev.third_party_camera_frames[0]
            elif ev.frame is not None:
                frame = ev.frame

            frame_idx += 1
            geom = hud_bottom = overlay = None
            if ai_mode:   # program paneli + prompt kutusu; HUD yazilari bunlarin ustune kayar
                geom = ai_control.layout(ai, screen.get_size(), font.get_linesize())
                hud_bottom = geom[1].top - 10
                overlay = lambda: ai_control.draw_panel(screen, font, ai, geom)
            draw(screen, frame, font, font_big, hint_until, hint, clock.get_fps(), mouse.enabled,
                 "3. sahis" if third_person else "1. sahis", ai_mode,
                 show_crosshair=not third_person, target_ok=target_ok,
                 target_label=target_label, held_name=held_name,
                 toast=toast if time.time() < toast_until else "",
                 hud_bottom=hud_bottom, overlay=overlay)
            clock.tick(60)
    finally:
        pygame.quit()
        c.stop()


if __name__ == "__main__":
    main()
