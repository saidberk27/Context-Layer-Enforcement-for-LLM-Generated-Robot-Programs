# L0-L5 benchmark

| Level | Prompt | Checks before running |
|---|---|---|
| L0 | request + two examples | none |
| L1 | + skill list + object list | none |
| L2 | same program as L1 | parses, known skill, argument count, objects exist |
| L3 | same program as L1 | + symbolic run: every step's precondition holds |
| L4 | same program as L1 | + rules K1, K2 (LTLf on the predicted trace) |
| L5 | L4 + error message back to the LLM, up to 3 repairs | as L4 |
| L4R | L4 + up to 3 plain resamples, no error message | as L4 |

K1: no metal item in the microwave. K2: a container that is opened must be closed again. The rules are in no prompt.

- `cases.py`: requests, labels and goals. Dev kitchen: FloorPlan25. Test kitchens: 5, 14, 17. Frozen (commit "Freeze L0-L5
  benchmark") before any test program was generated.
- `levels.py`: prompts, checks, repair loop. `run.py`: survey, generation, simulator runs, demo tally.
- `runs/`: raw logs. `pilot/` and `dev/` were used to debug the runner; only `test/` and `demo/` are reported.
- Goals and rule violations are read from the true simulator state, which neither the robot nor the LLM sees.
- API errors (HTTP 429) are retried and logged; they never count as a robot run. No robot run is removed.
- Each distinct program is executed once per kitchen and shared by every case/level/repeat that produced it.
- Confidence intervals: 95% bootstrap over task templates (paraphrases, kitchens and repeats of one task are not independent).

```bash
# inside WSL, project folder
bash bench/wsl.sh survey --scenes 5 14 17
bash bench/wsl.sh gen --split test --repeats 3
bash bench/wsl.sh exec --split test --scene 5     # and 14, 17
bash bench/wsl.sh demo --profile home --n 5       # and fresh
python bench/analyze.py --split test --tex        # needs only numpy
```

## Interface screenshots

`bench/shots.py` replays logged programs in the demo window and writes `report/figures/ui_*.png` (command in its docstring; no LLM calls).
