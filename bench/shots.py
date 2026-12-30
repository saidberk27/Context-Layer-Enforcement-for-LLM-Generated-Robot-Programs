"""Screenshots of the demo window for the report: replays LOGGED programs in the real two-robot UI (no new LLM calls).

Run in the WSL venv:  xvfb-run -s "-screen 0 1280x720x24 +extension GLX" python -u bench/shots.py
A, B, C       first measured run of both robots (bench/runs/demo/*.jsonl)
gate_K1       the program Robot 2 wrote for B, given to Robot 1's pre-check
gate_K2       a development-kitchen program that leaves the fridge open (bench/runs/dev), given to Robot 1's pre-check
"""

import json
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent)]
import pygame  # noqa: E402

import run as R  # noqa: E402

demo_duo = R.demo_duo
OUT = HERE.parent / "report" / "figures"
FP, W, H = 25, 1280, 800


def logged(path, ok):
    for line in open(HERE / "runs" / path, encoding="utf-8"):
        r = json.loads(line)
        if ok(r):
            return r
    raise SystemExit(f"no logged program in {path}")


def first(profile, key):
    r = logged(f"demo/{profile}.jsonl", lambda r: r["scenario"] == key and r.get("code"))
    print(f"{profile} {key}: run {r['run']}, measured status: {r['status']}", flush=True)
    return r["prompt"], r["code"], r["status"]


def play(bot, prompt, code):
    R.reset(bot, FP)
    bot.ai.llm = lambda *a: (code, 1, "recorded")
    bot.ai.submit(prompt)
    t = time.time()
    while bot.ai.busy and time.time() - t < 150:
        if bot.ai.generating:
            time.sleep(0.05)
            bot.ai._poll()
        else:
            bot.step(3)
    for _ in range(4):
        bot.step(1)
    return bot.ai.status


def draw(bots, name, w=W, h=H, prompt_bar=True):
    screen = pygame.display.set_mode((w, h))
    fs = 14
    font = pygame.font.SysFont("dejavusansmono,monospace", fs)
    fbig = pygame.font.SysFont("dejavusansmono,monospace", fs + 6, bold=True)
    screen.fill((8, 8, 14))
    bar = demo_duo.BAR_H + 16 if prompt_bar else 0
    cw = w // len(bots)
    for i, b in enumerate(bots):
        demo_duo.draw_bot(screen, font, fbig, b, pygame.Rect(i * cw, 0, cw - (4 if i < len(bots) - 1 else 0), h - bar))
    if prompt_bar:
        demo_duo.draw_prompt(screen, font, R.demo_duo.ai_control.PromptBox(),
                             pygame.Rect(10, h - demo_duo.BAR_H - 8, w - 20, demo_duo.BAR_H), False)
    pygame.image.save(screen, str(OUT / f"ui_{name}.png"))
    print("saved", name, flush=True)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    bots = [R.make_bot(FP, p) for p in ("home", "fresh")]
    os.environ["SDL_VIDEODRIVER"] = "dummy"          # only after Unity has started: Unity reads this variable too
    pygame.init()
    with ThreadPoolExecutor(2) as pool:
        for b in bots:
            b.third_person = True
        try:
            for key in "ABC":
                jobs = [(b,) + first(b.profile, key) for b in bots]
                now = list(pool.map(lambda j: play(*j[:3]), jobs))
                for j, s in zip(jobs, now):
                    print(f"  {j[0].profile}: replay status: {s}", flush=True)
                draw(bots, key)
            prompt, code, _ = first("fresh", "B")
            print("  gate:", play(bots[0], prompt, code), flush=True)
            draw(bots[:1], "gate_K1", W // 2, 620, False)
            p = logged("dev/programs.jsonl", lambda p: p["case"] == "25-S-bread_fridge-o" and p["checks"]["L1"]["kind"] == "K2")
            print("  gate:", p["text"], "|", play(bots[0], p["text"], p["programs"]["L1"]), flush=True)
            draw(bots[:1], "gate_K2", W // 2, 620, False)
        finally:
            for b in bots:
                b.stop()
    print("SHOTS_DONE", flush=True)


if __name__ == "__main__":
    main()
