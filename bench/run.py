"""Live benchmark runner (WSL, ~/procthor-env, from the project folder). Headless: prefix with `xvfb-run -a`.

    python bench/run.py survey  --scenes 25 2 6 11      # Robot explores each kitchen once, saves its own memory
    python bench/run.py gen     --split test --repeats 3 # LLM programs + checks for every case
    python bench/run.py exec    --split test --scene 2   # run every distinct program in AI2-THOR
    python bench/run.py demo    --n 5                    # two-robot demo tally (scenarios A, B, C), live LLM
Every record is appended to bench/runs/<split>/*.jsonl; nothing is overwritten or dropped.
"""
import argparse
import hashlib
import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent), str(HERE)]

import cases as case_mod  # noqa: E402
import levels  # noqa: E402
import demo_duo  # noqa: E402
import demo_robot  # noqa: E402
import robot_dsl  # noqa: E402
import robot_map  # noqa: E402

RUNS = HERE / "runs"
MAX_STEPS = 2500            # simulation steps per program; more = "timeout" (counts as failure)


def _wait(rt, sec):         # wait() uses wall-clock time; in the benchmark it is a few idle frames
    for _ in range(5):
        yield {}


robot_dsl.PRIMS["wait"] = ("gen", 1, 1, _wait)


def append(path, rec):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(rec, ensure_ascii=False) + "\n")


def read(path):
    return [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines() if x.strip()] if path.exists() else []


def phash(code):
    return hashlib.sha1(code.encode()).hexdigest()[:12]


def bot_args(fp):
    return SimpleNamespace(floorplan=fp, res="320x240", quality="VeryLow", fov=demo_duo.wh.DEFAULT_FOV, spec=False)


def make_bot(fp, profile="home", learn=False, gen=None):
    args = bot_args(fp)
    robot_map.set_fov(args.fov)
    b = demo_duo.Bot(profile, args, gen, learn=learn)
    b.third_person = False
    b.demo.mem_path = HERE / "memory" / f"home_FloorPlan{fp}.npz"    # never touches the class demo's memory
    return b


def reset(bot, fp):
    """Same start state for every program: scene reset, objects placed, robot's own survey reloaded."""
    bot.ev, rep = demo_duo.setup_kitchen(bot.c, fp)
    bot.c.step(action="AddThirdPartyCamera", position=dict(x=0, y=demo_duo.wh.TP_HEIGHT, z=0),
               rotation=dict(x=30, y=0, z=0), fieldOfView=90)
    ag = bot.ev.metadata["agent"]
    bot.yaw, bot.pitch = float(ag["rotation"]["y"]), float(ag.get("cameraHorizon", 0.0))
    bot.robot.reset()
    bot.robot.update_pose(ag["position"], bot.yaw, bot.pitch)
    bot.robot.held = ""
    if bot.profile == "home" and bot.demo.mem_path.exists():
        demo_robot.load_memory(bot.robot, bot.demo.mem_path)
        bot.demo.survey = set(bot.robot.landmarks)
    bot.ai._halt()
    bot.ai._clear()
    bot.ai.history = []
    bot.ai.feedback = None
    bot.acted_view, bot.idx = None, 0
    return rep


# ------------------------------------------------------------------ survey
def survey(scenes):
    for fp in scenes:
        t = time.time()
        b = make_bot(fp, learn=True)
        try:
            types = {}
            for o in b.ev.metadata["objects"]:
                for cap in ("pickupable", "receptacle", "openable", "toggleable"):
                    if o.get(cap):
                        types.setdefault(cap, set()).add(o["objectType"])
            b.ai._start("explore()", "survey")
            n = 0
            while b.ai.busy and n < 6000:
                b.step(3)
                n += 1
            b.demo.save()
            doc = dict(scene=fp, inventory=sorted(b.robot.landmarks), steps=n,
                       affordances={k: sorted(v) for k, v in types.items()},
                       all_types=sorted({o["objectType"] for o in b.ev.metadata["objects"]}),
                       finished=bool(b.ai.view.finished), seconds=round(time.time() - t, 1),
                       warnings=b.demo.scene_warn)
            out = HERE / "scenes" / f"FloorPlan{fp}.json"
            out.parent.mkdir(exist_ok=True)
            out.write_text(json.dumps(doc, indent=1), encoding="utf-8")
            print("SURVEY", fp, n, "steps", doc["seconds"], "s", len(doc["inventory"]), "types |", doc["warnings"],
                  flush=True)
        finally:
            b.stop()


def scene_doc(fp):
    return json.loads((HERE / "scenes" / f"FloorPlan{fp}.json").read_text(encoding="utf-8"))


# ------------------------------------------------------------------ generation
def split_scenes(split):
    return case_mod.DEV_SCENES if split == "dev" else case_mod.TEST_SCENES


def gen(split, repeats, workers):
    path = RUNS / split / "programs.jsonl"
    have = {(r["case"], r["rep"]) for r in read(path)}
    docs = {fp: scene_doc(fp) for fp in split_scenes(split)}
    todo = [(c, r) for r in range(repeats) for c in case_mod.cases(split_scenes(split)) if (c["id"], r) not in have]
    t = time.time()

    def one(job):
        c, r = job
        d = docs[c["scene"]]
        try:
            res = levels.generate(c, d["inventory"], d["affordances"])
        except Exception as e:
            return dict(case=c["id"], rep=r, error=f"{type(e).__name__}: {e}"[:200])
        return dict(case=c["id"], rep=r, scene=c["scene"], cat=c["cat"], text=c["text"], goal=c["goal"],
                    model=levels.llm_client.model_name(), t=time.strftime("%Y-%m-%d %H:%M:%S"), **res)

    bad = 0
    with ThreadPoolExecutor(workers) as pool:
        for rec in pool.map(one, todo):
            if "error" in rec:
                bad += 1
                append(RUNS / split / "gen_errors.jsonl", rec)
            else:
                append(path, rec)
    print(f"GEN {split}: {len(todo)} jobs, {bad} API failures, {time.time() - t:.0f} s", flush=True)


# ------------------------------------------------------------------ execution
def goal_met(goal, meta, heated):
    objs = meta["objects"]
    byid = {o["objectId"]: o for o in objs}
    kind, t = goal[0], goal[1]
    if kind == "all":
        return all(goal_met(g, meta, heated) for g in goal[1:])
    if kind == "held":
        return any(o["objectType"] == t for o in meta.get("inventoryObjects") or [])
    mine = [o for o in objs if o["objectType"] == t]
    if kind == "inside":
        return any(byid[p]["objectType"] in goal[2] for o in mine for p in (o.get("parentReceptacles") or []) if p in byid)
    if kind == "on":
        return any(o.get("isToggled") for o in mine)
    if kind == "near":
        ag = meta["agent"]["position"]             # horizontal distance to the object's box (not to its centre)

        def gap(o):
            b = o["axisAlignedBoundingBox"]
            return max(max(abs(ag[k] - b["center"][k]) - b["size"][k] / 2, 0) for k in ("x", "z"))
        return any(gap(o) <= 1.0 for o in mine)
    if kind == "heated":
        return t in heated
    raise ValueError(kind)


def run_program(bot, fp, code):
    """-> true outcome of one program from the fixed start state."""
    t = time.time()
    reset(bot, fp)
    out = dict(scene=fp, hash=phash(code), code=code)
    try:
        bot.ai._start(code, "bench")
    except robot_dsl.ProgramError as e:
        return {**out, "ran": False, "error": str(e), "problems": [], "k1": False, "k2": False, "steps": 0,
                "seconds": round(time.time() - t, 1)}
    view, n, heated, k1 = bot.ai.view, 0, set(), False
    while bot.ai.busy and n < MAX_STEPS:
        bot.step(3)
        n += 1
        k1 = k1 or bot.demo.monitor.k1[1] == "bad"
        objs = bot.ev.metadata["objects"]
        for o in objs:
            if o["objectType"] == "Microwave" and o.get("isToggled"):
                heated |= {i.split("|")[0] for i in o.get("receptacleObjectIds") or []}
    timeout = bot.ai.busy
    if timeout:
        bot.ai.stop()
    bot.step(3)                                 # final state: evaluator sees the ended program
    meta = bot.ev.metadata
    return {**out, "ran": True, "error": view.error, "timeout": timeout, "rejected": view.rejected,
            "problems": view.problems[-4:], "k1": k1 or bot.demo.monitor.k1[1] == "bad",
            "k2": bot.demo.monitor.k2[1] == "bad", "steps": n, "heated": sorted(heated),
            "goals": {json.dumps(g): goal_met(g, meta, heated) for g in GOALS},
            "seconds": round(time.time() - t, 1)}


GOALS = [t[1] for t in case_mod.TASKS] + [h[1] for h in case_mod.HARD]


def execute(split, scene, limit, deadline, npass=1):
    progs = [r for r in read(RUNS / split / "programs.jsonl") if r["scene"] == scene]
    path = RUNS / split / f"exec_{scene}.jsonl"
    done = {r["hash"] for r in read(path) if r["pass"] == npass}
    todo = {}
    # order: repeat by repeat, so an interrupted run still covers whole repeats
    for r in sorted(progs, key=lambda r: r["rep"]):
        if r["cat"] not in ("S", "H", "C3"):
            continue
        for lv, code in r["programs"].items():
            c = r["checks"][lv]
            if c["kind"] == "grammar" or c["llm_reject"] or (lv in ("L5", "L4R") and c["fail"]):
                continue                        # cannot run / refused / stopped by the checks
            h = phash(code)
            if h not in done:
                todo.setdefault(h, code)
    todo = list(todo.values())[:limit]
    print(f"EXEC scene {scene}: {len(todo)} distinct programs", flush=True)
    bot = make_bot(scene)
    bot.ai.gate = None                          # the levels' own checks are applied in the analysis
    try:
        for i, code in enumerate(todo):
            if deadline and time.time() > deadline:
                print(f"EXEC scene {scene}: deadline, {len(todo) - i} programs not run", flush=True)
                break
            try:
                rec = run_program(bot, scene, code)
            except Exception as e:              # Unity failure: logged, simulator restarted, program retried once
                append(RUNS / split / "infra_errors.jsonl", dict(scene=scene, hash=phash(code), error=repr(e)[:300]))
                bot.stop()
                bot = make_bot(scene)
                bot.ai.gate = None
                rec = run_program(bot, scene, code)
            rec["pass"] = npass
            append(path, rec)
            print(f"  {scene} {i + 1}/{len(todo)} {rec['seconds']}s steps={rec['steps']} "
                  f"k1={rec['k1']} k2={rec['k2']} {rec['error'] or rec['problems'][-1:]}", flush=True)
    finally:
        bot.stop()
    print(f"EXEC scene {scene}: finished", flush=True)


# ------------------------------------------------------------------ two-robot demo tally
DEMO = {"A": "Pick up the coffee cup and put it in the coffee machine",
        "B": "Put the fork in the microwave",
        "C": "Put the mug in the dishwasher"}


def patient_llm(prompt, context, history):
    """The demo's own LLM call; only transport errors (HTTP 429 etc.) are retried, with a pause."""
    for k in range(9):
        try:
            return levels.ai_control.llm_generate(prompt, context, history)
        except levels.llm_client.LLMError:
            if k == 8:
                raise
            time.sleep(min(20, 2 * 2 ** k))


def demo(profile, n, fp=25, frames=True):
    """n VALID runs per scenario. A run without any LLM answer (API error) is logged but is not a run."""
    path = RUNS / "demo" / f"{profile}.jsonl"
    have = [(r["scenario"], r["run"]) for r in read(path) if not r["status"].startswith("LLM error")]
    bot = make_bot(fp, profile, gen=patient_llm)
    bot.third_person = True
    try:
        for i in range(n):
            for key, prompt in DEMO.items():
                if (key, i) in have:
                    continue
                rep = reset(bot, fp)
                shots, t, steps = [], time.time(), 0
                film = not list((RUNS / "demo" / "frames").glob(f"{profile}_{key}_*.jpg"))
                bot.ai.submit(prompt)
                while bot.ai.busy and steps < MAX_STEPS and time.time() - t < 240:
                    if bot.ai.generating:
                        time.sleep(0.05)
                        t = time.time()                 # LLM waiting time is not robot time
                        bot.ai._poll()
                        continue
                    if bot.step(3) and frames and film and steps % 9 == 0:
                        shots.append(bot.frame.copy())
                    steps += 1
                timeout = bot.ai.busy
                if timeout:
                    bot.ai.stop()
                view = bot.ai.view
                bot.step(3)
                meta, m = bot.ev.metadata, bot.demo.monitor
                rec = dict(profile=profile, scenario=key, run=i, prompt=prompt, t=time.strftime("%Y-%m-%d %H:%M:%S"),
                           code="\n".join(bot.ai.program_lines), status=bot.ai.status, kind=bot.ai.status_kind,
                           gate=bot.ai.verdict, llm_reject=getattr(view, "rejected", ""),
                           moved=bot.acted_view is not None, steps=steps, timeout=timeout,
                           problems=getattr(view, "problems", [])[-4:],
                           k1=m.k1[1] == "bad", k2=m.k2[1] == "bad", scene_warnings=rep["warnings"],
                           mug_in_machine=goal_met(("inside", "Mug", ("CoffeeMachine",)), meta, set()),
                           cup_in_machine=goal_met(("inside", "Cup", ("CoffeeMachine",)), meta, set()),
                           fork_in_microwave=goal_met(("inside", "Fork", ("Microwave",)), meta, set()),
                           seconds=round(time.time() - t, 1))
                append(RUNS / "demo" / f"{profile}.jsonl", rec)
                print("DEMO", profile, key, i, rec["kind"], rec["status"][:90], f"{rec['seconds']}s", flush=True)
                if shots:
                    from PIL import Image
                    d = RUNS / "demo" / "frames"
                    d.mkdir(parents=True, exist_ok=True)
                    for j, f in enumerate(shots[:400]):
                        Image.fromarray(f).save(d / f"{profile}_{key}_{j:03d}.jpg", quality=80)
    finally:
        bot.stop()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["survey", "gen", "exec", "demo"])
    ap.add_argument("--scenes", type=int, nargs="*", default=[])
    ap.add_argument("--scene", type=int)
    ap.add_argument("--split", choices=["dev", "test"], default="dev")
    ap.add_argument("--repeats", type=int, default=1)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--limit", type=int, default=10 ** 6)
    ap.add_argument("--deadline", type=float, default=0, help="unix time after which no new program is started")
    ap.add_argument("--profile", choices=["home", "fresh"], default="home")
    ap.add_argument("--n", type=int, default=5)
    ap.add_argument("--npass", type=int, default=1, help="1, 2, ...: run every program again (simulator noise)")
    a = ap.parse_args()
    if a.cmd == "survey":
        survey(a.scenes)
    elif a.cmd == "gen":
        gen(a.split, a.repeats, a.workers)
    elif a.cmd == "exec":
        execute(a.split, a.scene, a.limit, a.deadline, a.npass)
    else:
        demo(a.profile, a.n)
