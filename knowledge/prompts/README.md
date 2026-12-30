# Prompts (POML)

Three prompts for the environment pipeline. They are written in [POML](https://github.com/microsoft/poml)
(`pip install poml`). **Untested drafts**: nothing has been rendered or sent to a model yet. Render with the
Python SDK and check the current signature in the POML docs, roughly:

```python
from poml import poml
messages = poml("knowledge/prompts/answerer.poml", context={...}, chat=True)
```

Files read with `<let src=...>` are resolved relative to the `.poml` file.

| Prompt | Runs | Reads itself | Context the caller must pass | Output |
|---|---|---|---|---|
| `designer.poml` | once per robot / question-bank revision | `robot/robot.json`, `environment/questions/seed.json` | none | JSON object: new questions, sections, gaps, notes |
| `extractor.poml` | once per camera frame, vision-capable model | `robot/robot.json` | `frame` {id, pose{x,y,heading_deg,pitch_deg}}, `detections` [{label, bearing_deg, range_m, height_m}], `map_text`, `wanted` [feature names]; the image itself is attached by `run_agents.py extract` as an `image_url` part, not by POML | JSON array of observations; harness adds ids, timestamps, extractor info and the frame as evidence |
| `answerer.poml` | once per environment, after extraction | `robot/robot.json`, `environment/questions/seed.json` | `observations`, `priors`, `decisions` (see below) | JSON array of answers, one per question |

A fourth prompt, `ltlf_spec.md`, belongs to the **LTLf subagent** (`tools/ltlf_agent.py`, used by
`tools/approve.py --suggest`, `run_agents.py ltlf` and the simulator UI). It is a plain template, not POML, because the
simulator calls it too and must not need `poml`. The model sees **only the command, never the program**, and writes the
LTLf clauses of what was asked. `tools/ltlf_spec.py` then checks whether the program's compiled clauses (from the
deterministic `tools/ltlf_compiler.py`) guarantee each of them. Placeholders filled by the harness: `{{atoms}}`,
`{{classes}}`, `{{decisions}}`; the user message is `Command: <text>`. Output: `{clauses: [{id, role, nl, formula}],
missing_atoms, notes}`. The harness drops clauses that do not parse, use unknown atoms or repeat an id.

## Context the answerer expects (flat, pre-formatted)

POML templates are kept simple on purpose, so the caller flattens the data:

* `observations`: [{id, feature, subject_text, value_text, location_text, confidence, notes}]
* `priors`: [{id, class, parent, description, properties_text}], **only priors with status `active`**
  (drafts must never reach the model). Include inherited properties in `properties_text`.
* `decisions`: [{id, kind, statement_en, rationale_en, applies_to_text}], only decisions with status `active`.

## Harness duties (not done by the model; implemented in `tools/run_agents.py` except the vision call)

Add `schema_version`, ids, timestamps, `extractor` / `answered_by`; validate the reply with
`validate.py` (`env_observation` lines, `env_answer` documents); reject answers whose `evidence` refs do not
exist in the supplied context.
