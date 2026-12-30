# From program to LTLf: `tools/ltlf_compiler.py`

Every program the LLM (or the rule parser) produces is translated into `ltlf-v1` clauses (grammar:
[ltlf-syntax.md](ltlf-syntax.md)) by a deterministic compiler. No model is involved, so the same program always
gives the same clauses, offline.

```bash
python knowledge/tools/ltlf_compiler.py --selftest
python knowledge/tools/ltlf_compiler.py --run run-20261212T120000-123 --trace knowledge/runtime/traces/run-20261212T120000-123.jsonl
python knowledge/tools/ltlf_compiler.py --code 'if pick_up("Cup"):\n    put_on("Table")'
```

## What a clause says

The compiler symbolically executes the program once and writes down what a run that follows the program must look
like **on the trace**, using only atoms of `runtime/atoms/atoms.core.json`. A trace step records atom values, not
commands, so a command is translated into the state it should leave behind (its *achievement*):

| Command | Achievement | Atoms (status) |
|---|---|---|
| `pick_up("X")` | the gripper holds X | `holding_x` (implemented) |
| `put_on("S")` | near S and the gripper is empty again (a proxy: there is no "on" sensor) | `near_s`, `holding_nothing` (implemented) |
| `drop()` | the gripper is empty | `holding_nothing` |
| `find("X")` | X is in memory | `known_x` |
| `goto_object("X")` | near X | `near_x` |
| `aim("X")` | X is visible | `see_x` |
| `explore()` | the whole area is mapped | `explored_all` (**planned**: clause cannot be checked yet) |

Moves, turns, `scan`, `goto(x, y)`, `wait`, `say` have no atom and produce nothing by themselves.

## From structure to formula

| Program | Clause |
|---|---|
| statement `pick_up("A")` | goal `F holding_a` |
| `a; b; c` | ordering `F (a & F (b & F c))` (`program_flow`) |
| `if pick_up("A"): put_on("S")` or `ok = pick_up("A")` + `if ok:` | `F holding_a -> F (holding_a & F (near_s & holding_nothing))`; the else path becomes `G !holding_a -> ...` |
| `if see("A"): ...` (also `known`, `holding()`, `distance_to("X") < 1.5`, `front() < 0.45`, `not`, `and`, `or`) | `F (c & <then path>) \| F (!c & <else path>)` |
| any other condition (no atom) | a branch that is the only one with an effect is **optional** (no clause, a note); if both have effects, one of the two paths must have happened |
| `for i in range(n)` with known `n` | unrolled, at most 2 repetitions (a note says so); a loop with `break` / `return` counts once |
| `while c:` | like `if c:` (the body may run zero times); `while True:` counts once |
| user function `def f(o): ...` | inlined at the call, with constant arguments |
| statements after an `if ...: break / continue / return` | optional |
| program that calls `move_*` | safety `G !collided` (`no_collision`) |

Variables and arguments are constant-folded (`target = "Cup"; pick_up(target)` is understood). An object that is not
a known constant yields no clause and a note.

Roles: `goal`, `ordering` (`program_flow`), `postcondition` (`conditional_flow`, when the flow contains `->` or `|`),
`safety`. The clauses are only as strong as the program: a `pick_up` that sits inside a branch the compiler cannot
decide is not required.

## Command vs program (the other half)

A formula derived from a program cannot reveal a wrong program. So the LTLf subagent (`tools/ltlf_agent.py`) also asks a
model for the LTLf of the **command alone** (`prompts/ltlf_spec.md`, the model never sees the program) and then runs
`tools/ltlf_spec.py cross_check`: for each clause of the command, it enumerates every trace up to 5 steps over the atoms
involved (the gripper cannot be empty and full at once) and looks for one that satisfies all related compiled clauses
but violates the command's clause.

* `covered`: none found; the program's clauses imply what was asked.
* `not_covered`: a counterexample run is shown (for example the program only picks up the *Cup* while the command asked
  for the remote). The clause is added to the proposal as `cmd_<id>` for the human to decide.

A conditional program (`if pick_up(..): ...`) does not guarantee its goal, so a command goal such as "pick it up" is
reported `not_covered` for it: that is correct, the program may end without having done it.

The simulator shows both: the compiled clauses of the running program, and `OK` / `FARK` marks for the command's own
clauses once the model has answered (box above the status line, bottom left; needs `CLINE_API_KEY`).

## Limits worth knowing

* Atoms about objects are only recorded for objects named as a **literal first argument** of an object command
  (`trace_recorder.program_objects`). A clause about an object the compiler found through a variable is reported as
  `unrecorded_objects` by the agent and evaluates to `undetermined`.
* `on_{obj}_{surface}` is still `planned`; `put_on` is therefore compiled to its proxy (near the surface, hands empty).
* A single atom value is sampled at primitive boundaries, so `see_x` in a condition is matched against the trace in
  the weak, existential form above rather than at the exact step the program looked.
* Every clause is re-parsed with `tools/ltlf_eval.py` before it is returned; one that does not parse, exceeds 1000
  characters or changes its atoms when printed is dropped with a note.
