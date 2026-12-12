# LTLf syntax: `ltlf-v1`

LTLf is linear temporal logic over **finite** traces. A formula is evaluated over the `step` lines of a
trace file (see `schema/trace.schema.json`); position 0 is the first step, the last step is the final one.
A trace always contains at least one step.

## Grammar

| Kind | Syntax | Meaning at position *i* |
|---|---|---|
| atom | `holding_cup` | the atom is true at step *i* |
| constants | `true` `false` `last` | `last` is true only at the final step |
| not | `!p` | |
| and / or | `p & q`, `p \| q` | |
| implies / iff | `p -> q`, `p <-> q` | |
| next (strong) | `X p` | there is a step *i+1* **and** `p` holds there (false at the last step) |
| next (weak) | `WX p` | if there is a step *i+1*, `p` holds there (true at the last step) |
| eventually | `F p` | `p` holds at some step *j >= i* |
| always | `G p` | `p` holds at every step *j >= i* up to the end |
| until | `p U q` | `q` holds at some *j >= i* and `p` holds at all steps before *j* |
| release | `p R q` | dual of `U` |

Always parenthesise binary sub-formulas: `G (before_noon -> !tv_on)`. Do not rely on operator precedence.
The reference evaluator (`tools/ltlf_eval.py`) parses, tightest first: `! X WX F G`, then `U R` (right-associative),
then `&`, then `|`, then `->` `<->` (right-associative).

## Atoms

* Lower-case identifiers: `[a-z][a-z0-9_]*`. `last`, `true`, `false` are reserved.
* Operators are upper-case (`X WX F G U R`), so they never collide with atoms.
* Parametric atoms are written with an object class lower-cased and appended: `holding_cup`,
  `near_sofa`, `on_remotecontrol_coffeetable`. In templates the parameter is a placeholder: `holding_{obj}`.
* Every atom must exist in the atom dictionary (`schema/atoms.schema.json`). An atom whose status is
  `planned` or `missing_sensor` makes the formula **unenforceable** until a sensor / grounding exists.
* Time of day is an ordinary atom grounded by a clock (`before_noon`), not special syntax.

## Examples

| Meaning | Formula |
|---|---|
| Eventually hold the remote | `F holding_remotecontrol` |
| Pick it up, then later put it on the coffee table | `F (holding_remotecontrol & F on_remotecontrol_coffeetable)` |
| Never hold anything while moving fast near people (safety) | `G !(near_person & holding_anything)` |
| While before noon the TV must be off (restriction) | `G (before_noon -> !tv_on)` |
| Finish with empty hands | `F (last & holding_nothing)` |

## Sampling

One trace step is one logical event (primitive start / end, sensor update), **not** one simulation frame.
The sampling mode is declared in the atom dictionary (`sampling.mode`, default `primitive_boundary`).
