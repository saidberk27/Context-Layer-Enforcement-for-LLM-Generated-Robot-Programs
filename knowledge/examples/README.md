# Examples

Illustrative documents that show what the schemas expect. **They are invented**: no human made or approved
these decisions or records, and nothing in the rest of the knowledge layer may depend on them. Their ids start
with `example.` / `hd.example.` / `rec.example.`, and the decisions are `suspended` so they can never be applied.

```bash
python knowledge/validate.py human_decision knowledge/examples/human_decisions/*.json
python knowledge/validate.py record knowledge/examples/record_pick_remote.json
python knowledge/validate.py trace knowledge/examples/trace_pick_remote.jsonl
```

Real data lives in `runtime/` and `environment/`.
