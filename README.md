# Context-Layer Enforcement for LLM-Generated Robot Programs

CMP 728 Robot Learning, final project (Track A / A8), Said Berk, Hacettepe University.

An LLM turns a household request into a small robot program. This project measures what happens when a
*context layer* (skill list, object list, safety rules) is enforced at increasing levels, L0 to L5, before the
program reaches a simulated robot in AI2-THOR.

| Path | Content |
|---|---|
| `report/` | Final report (PDF + LaTeX) |
| `presentation/` | Final slides, speaker notes, `results.tex` (generated from the run logs) |
| `bench/` | L0-L5 benchmark: cases, checks, runner, raw logs, analysis. See `bench/README.md` |
| `demo_duo.py`, `demo_robot.py`, `run_demo.bat`, `demo/` | Two-robot live demo. See `demo/DEMO.md` |
| `robot_dsl.py`, `robot_map.py`, `sim_sensors.py`, `ai_control.py`, `walk_house.py` | Robot language, mapping, simulated detector, LLM panel, simulator loop |
| `knowledge/` | Knowledge layer: schemas, prompts, LTLf evaluator and compiler |
| `presentation/archive/` | Superseded draft slides. **Their numbers are estimates, not measurements** |

## Setup

WSL2 Ubuntu 22.04, Python 3.10, `pip install -r requirements.txt` in `~/procthor-env` (or see `DOCKER.md`).
Copy `.env.example` to `.env` and add an API key; `.env` is never committed.

## Reproduce the numbers

From the committed logs, without simulator or LLM:

```bash
python bench/analyze.py --split test --tex
```

Live, headless (needs the API key): see `bench/README.md`.

## Not implemented

The proposal and the progress report also describe an EAI/VirtualHome setup, an RMDL file format, a learned
name-matching encoder and rule K3 (stove). None of these is in this repository and no result here depends on them.
