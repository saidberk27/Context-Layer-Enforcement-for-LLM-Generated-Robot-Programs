#!/usr/bin/env python3
"""Harness for the environment agents (POML prompts in knowledge/prompts/).

    python knowledge/tools/run_agents.py designer [--dry-run]
        render designer.poml, ask the LLM, check the reply and save it as a PROPOSAL under
        environment/questions/proposals/ (never merged automatically: a human reviews it)

    python knowledge/tools/run_agents.py answerer --env-id ID --observations FILE.jsonl [--house-id X] [--dry-run]
        flatten observations + ACTIVE priors + ACTIVE human decisions, render answerer.poml, ask the LLM,
        validate every answer, and write environment/ontologies/ID.json. A reply with problems is written
        to environment/ontologies/rejected/ID.json instead.

    python knowledge/tools/run_agents.py wrap-observations --reply REPLY.json --frame-id F \
        --pose x,y,heading,pitch --extractor-id ID --kind vlm|llm|deterministic [--model M] --out FILE.jsonl
        turn an extractor model's reply (JSON array) into schema-valid observation lines (appended to FILE).
        Rendering extractor.poml with a camera image and sending it to a vision model is not done here.

Needs: pip install poml "jsonschema>=4.18";  the LLM is the project's llm_client (CLINE_API_KEY in .env).
Nothing here has been run yet.
"""
import argparse
import datetime
import json
import re
import sys
from pathlib import Path

TOOLS_DIR = Path(__file__).resolve().parent
KNOWLEDGE_DIR = TOOLS_DIR.parent
ROOT = KNOWLEDGE_DIR.parent
for _p in (str(ROOT), str(KNOWLEDGE_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import validate   # noqa: E402  (knowledge/validate.py)
from jsonschema import Draft202012Validator   # noqa: E402

SCHEMA_VERSION = "0.1.0"
SCHEMAS = validate.load_schemas()
REGISTRY = validate.make_registry(SCHEMAS)
ROLES = {"human": "user", "ai": "assistant", "system": "system"}
FRAME = {"name": "robot_odometry", "units": "m", "origin": "robot start pose of the mapping run",
         "axes": "+y = initial heading, +x = initial right; heading 0 = +y, positive = clockwise"}


# --------------------------------------------------------------------------------------
# small helpers
# --------------------------------------------------------------------------------------
def now_iso():
    return datetime.datetime.now(datetime.timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z")


def load_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write_json(path, doc):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(doc, indent=2, ensure_ascii=False) + "\n", encoding="utf-8", newline="\n")


def load_dir(pattern):
    return [(p, load_json(p)) for p in sorted(KNOWLEDGE_DIR.glob(pattern))]


def schema_errors(name, doc):
    v = Draft202012Validator(SCHEMAS[name], registry=REGISTRY,
                             format_checker=Draft202012Validator.FORMAT_CHECKER)
    return [f"/{'/'.join(str(p) for p in e.absolute_path)}: {e.message}"
            for e in sorted(v.iter_errors(doc), key=lambda e: str(list(e.absolute_path)))]


def robot_ref():
    ref = KNOWLEDGE_DIR / "robot" / "robot.ref.json"
    return load_json(ref) if ref.exists() else None


# --------------------------------------------------------------------------------------
# POML + LLM
# --------------------------------------------------------------------------------------
def to_messages(rendered):
    msgs = rendered.get("messages", rendered) if isinstance(rendered, dict) else rendered
    out = []
    for m in msgs:
        role = m.get("role") or ROLES.get(m.get("speaker"), "user")
        content = m["content"]
        if isinstance(content, list):
            content = "\n".join(p.get("text", "") if isinstance(p, dict) else str(p) for p in content)
        out.append({"role": role, "content": content})
    return out


def render(prompt, context):
    try:
        from poml import poml
    except ImportError:
        sys.exit('poml is not installed: pip install poml')
    path = str(KNOWLEDGE_DIR / "prompts" / prompt)
    try:
        rendered = poml(path, context=context, chat=True, format="openai_chat")
    except (TypeError, ValueError):         # older SDK without / with another 'format'
        rendered = poml(path, context=context, chat=True)
    return to_messages(rendered)


def ask(messages):
    import llm_client
    if not llm_client.available():
        sys.exit("no LLM configured: put CLINE_API_KEY into .env")
    print(f"asking {llm_client.model_name()} ...")
    return llm_client.chat(messages), llm_client.model_name()


def parse_json(text):
    fenced = re.search(r"```[a-zA-Z0-9]*\s*\n(.*?)```", text, re.S)
    if fenced:
        text = fenced.group(1)
    starts = [i for i in (text.find("{"), text.find("[")) if i >= 0]
    if not starts:
        raise ValueError("no JSON found in the reply")
    value, _ = json.JSONDecoder().raw_decode(text[min(starts):])
    return value


def show(messages):
    for m in messages:
        print(f"--- {m['role']} ({len(m['content'])} characters) ---")
        print(m["content"])


# --------------------------------------------------------------------------------------
# flatten knowledge for the prompts
# --------------------------------------------------------------------------------------
def active_priors():
    docs = load_dir("environment/priors/*.json")
    items = [p for _, d in docs for p in d["priors"]]
    by_class = {p["class"]: p for p in items}
    out = []
    for p in items:
        if p["status"] != "active":
            continue
        chain, cur, seen = [], p, set()
        while cur and cur["class"] not in seen:
            chain.append(cur)
            seen.add(cur["class"])
            cur = by_class.get(cur.get("parent"))
        props = {}
        for anc in reversed(chain):
            if anc["status"] == "active":          # a draft ancestor contributes nothing
                props.update(anc["properties"])
        text = "; ".join(
            f"{k} = {json.dumps(v['value'])}" + (f" {v['unit']}" if v.get("unit") else "")
            + (f" (confidence {v['confidence']})" if "confidence" in v else "")
            for k, v in props.items()) or "none"
        out.append({"id": p["id"], "class": p["class"], "parent": p.get("parent", ""),
                    "description": p["description"], "properties_text": text})
    refs = [{"id": d["id"], "version": d["version"]} for _, d in docs
            if any(p["status"] == "active" for p in d["priors"])]
    return out, refs


def active_decisions():
    out, refs = [], []
    for _, d in load_dir("runtime/human_decisions/*.json"):
        if d["status"] != "active":
            continue
        st, why = d["statement"], d.get("rationale", {})
        out.append({"id": d["id"], "kind": d["kind"], "statement_en": st.get("en") or st["original"],
                    "rationale_en": why.get("en") or why.get("original", ""),
                    "applies_to_text": json.dumps(d["applies_to"], ensure_ascii=False)
                    if d.get("applies_to") else "everywhere"})
        refs.append({"id": d["id"]})
    return out, refs


def flatten_observations(observations):
    out = []
    for o in observations:
        subject, loc = o.get("subject", {}), o.get("location")
        out.append({
            "id": o["id"], "feature": o["feature"],
            "subject_text": ", ".join(f"{k} {v}" for k, v in subject.items()) or "scene",
            "value_text": json.dumps(o["value"], ensure_ascii=False) + (f" {o['unit']}" if o.get("unit") else ""),
            "location_text": f"({loc['x']}, {loc['y']})" if loc else "unknown",
            "confidence": o["confidence"], "notes": o.get("notes", "")})
    return out


# --------------------------------------------------------------------------------------
# commands
# --------------------------------------------------------------------------------------
def cmd_designer(args):
    messages = render("designer.poml", {})
    if args.dry_run:
        show(messages)
        return 0
    text, model = ask(messages)
    reply = parse_json(text)
    bank = load_json(KNOWLEDGE_DIR / "environment" / "questions" / "seed.json")
    existing = {q["id"] for q in bank["questions"]}
    new = reply.get("new_questions", [])
    new_ids = {q.get("id") for q in new}
    problems = [f"new question '{q.get('id')}' already exists" for q in new if q.get("id") in existing]
    if new:
        problems += [f"new_questions {e}" for e in schema_errors(
            "env_questions", {"schema_version": SCHEMA_VERSION, "id": "questions.proposal",
                              "version": "0.0.1", "questions": new})]
    known = existing | new_ids
    for s in reply.get("sections", []):
        problems += [f"section '{s.get('name')}' refers to unknown question '{q}'"
                     for q in s.get("answers_questions", []) if q not in known]
    for g in reply.get("gaps", []):
        if g.get("question_id") not in known:
            problems.append(f"gap refers to unknown question '{g.get('question_id')}'")
    out = KNOWLEDGE_DIR / "environment" / "questions" / "proposals" / f"designer-{now_iso().replace(':', '')}.json"
    write_json(out, {"status": "proposal, not reviewed by a human", "model": model, "created_at": now_iso(),
                     "problems": problems, "reply": reply})
    print(f"{len(new)} new question(s), {len(reply.get('sections', []))} section(s), "
          f"{len(reply.get('gaps', []))} gap(s), {len(problems)} problem(s)")
    for p in problems:
        print("  -", p)
    print("saved", out)
    return 1 if problems else 0


def cmd_answerer(args):
    bank = load_json(args.bank)
    obs_path = Path(args.observations)
    observations = [json.loads(line) for line in obs_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    bad = [f"observation {i + 1} {e}" for i, o in enumerate(observations) for e in schema_errors("env_observation", o)]
    if bad:
        print("invalid observations, aborting:")
        print("\n".join("  - " + b for b in bad[:20]))
        return 1
    priors, prior_refs = active_priors()
    decisions, decision_refs = active_decisions()
    if not priors:
        print("note: no ACTIVE priors (all drafts?): prior-only questions will come back unknown")
    messages = render("answerer.poml", {"observations": flatten_observations(observations),
                                        "priors": priors, "decisions": decisions})
    if args.dry_run:
        show(messages)
        return 0
    text, model = ask(messages)
    reply = parse_json(text)
    if not isinstance(reply, list):
        print("the reply is not a JSON array")
        return 1

    questions = {q["id"]: q for q in bank["questions"]}
    allowed = {"observation": {o["id"] for o in observations}, "prior": {p["id"] for p in priors},
               "human_decision": {d["id"] for d in decisions}}
    needs = {"sensed": "sensor", "prior": "prior", "human": "human"}
    answers, problems, warnings, seen = [], [], [], set()
    for a in reply:
        a.setdefault("schema_version", SCHEMA_VERSION)
        a["answered_by"] = {"agent": "answerer", "model": model}
        a["answered_at"] = now_iso()
        qid = a.get("question_id")
        problems += [f"{qid} {e}" for e in schema_errors("env_answer", a)]
        if qid not in questions:
            problems.append(f"answer to unknown question '{qid}'")
        elif qid in seen:
            problems.append(f"question '{qid}' answered twice")
        seen.add(qid)
        for ev in a.get("evidence", []):
            if ev.get("kind") in allowed and ev.get("ref") not in allowed[ev["kind"]]:
                problems.append(f"{qid}: evidence {ev['kind']} '{ev.get('ref')}' was not supplied")
        q, basis = questions.get(qid), a.get("basis")
        if q and basis in needs and needs[basis] not in q["answerable_by"]:
            warnings.append(f"{qid}: basis '{basis}' although the question is answerable by {q['answerable_by']}")
        answers.append(a)
    problems += [f"question '{q}' has no answer" for q in questions if q not in seen]

    envelope = {
        "schema_version": SCHEMA_VERSION, "id": args.env_id, "version": "0.1.0", "captured_at": now_iso(),
        "frame": FRAME, "site": {"kind": "simulation", **({"house_id": args.house_id} if args.house_id else {})},
        "question_bank_ref": {"id": bank["id"], "version": bank["version"]},
        "prior_refs": prior_refs, "decision_refs": decision_refs,
        "observation_sets": [{"file": {"path": obs_path.resolve().relative_to(KNOWLEDGE_DIR).as_posix()
                                       if KNOWLEDGE_DIR in obs_path.resolve().parents else obs_path.name,
                                       "hash": validate.file_hash(obs_path)},
                              "extractor_id": ex}
                             for ex in sorted({o["extractor"]["id"] for o in observations})],
        "answers": answers,
    }
    if robot_ref():
        envelope["robot_ref"] = robot_ref()
    problems += [f"envelope {e}" for e in schema_errors("env_envelope", envelope)]
    unknown = [a["question_id"] for a in answers if a.get("basis") == "unknown"]
    required_unknown = [q for q in unknown if questions.get(q, {}).get("required")]

    target = KNOWLEDGE_DIR / "environment" / "ontologies" / ("rejected" if problems else "") / f"{args.env_id}.json"
    write_json(target, envelope)
    print(f"{len(answers)} answers; {len(unknown)} unknown ({len(required_unknown)} of them REQUIRED: "
          f"{required_unknown or 'none'})")
    for w in warnings:
        print("  warn  ", w)
    for p in problems:
        print("  PROBLEM", p)
    print("saved", target, "(REJECTED: fix the problems and rerun)" if problems else "")
    return 1 if problems else 0


def cmd_wrap(args):
    reply = parse_json(Path(args.reply).read_text(encoding="utf-8"))
    if not isinstance(reply, list):
        print("the reply is not a JSON array")
        return 1
    try:
        pose = dict(zip(("x", "y", "heading_deg", "pitch_deg"), (float(v) for v in args.pose.split(","))))
    except ValueError:
        print("--pose must be x,y,heading,pitch (numbers)")
        return 1
    safe = re.sub(r"[^A-Za-z0-9._-]", "-", args.frame_id)
    extractor = {"id": args.extractor_id, "kind": args.kind, **({"model": args.model} if args.model else {})}
    good, bad = [], []
    for n, item in enumerate(reply):
        obs = {"schema_version": SCHEMA_VERSION, "id": f"obs-{safe}-{n:02d}", "extractor": extractor,
               "feature": item.get("feature"), "observed_from": pose, "observed_at": now_iso(),
               "evidence": [{"kind": "frame", "ref": args.frame_id}], "confidence": item.get("confidence")}
        for key in ("subject", "value", "unit", "location", "notes"):
            if key in item:
                obs[key] = item[key]
        errs = schema_errors("env_observation", obs)
        (bad if errs else good).append((obs, errs))
    if good:
        out = Path(args.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        with open(out, "a", encoding="utf-8", newline="\n") as f:
            for obs, _ in good:
                f.write(json.dumps(obs, ensure_ascii=False, separators=(",", ":")) + "\n")
    print(f"{len(good)} observation(s) appended to {args.out}, {len(bad)} rejected")
    for obs, errs in bad:
        print(f"  rejected {obs['id']}: {errs[0]}")
    return 1 if bad else 0


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    d = sub.add_parser("designer")
    d.add_argument("--dry-run", action="store_true", help="print the rendered prompt, call no model")
    a = sub.add_parser("answerer")
    a.add_argument("--env-id", required=True)
    a.add_argument("--observations", required=True)
    a.add_argument("--bank", default=str(KNOWLEDGE_DIR / "environment" / "questions" / "seed.json"))
    a.add_argument("--house-id", default="", help="simulator scene id, stored as provenance only")
    a.add_argument("--dry-run", action="store_true", help="print the rendered prompt, call no model")
    w = sub.add_parser("wrap-observations")
    w.add_argument("--reply", required=True)
    w.add_argument("--frame-id", required=True)
    w.add_argument("--pose", required=True, help="x,y,heading_deg,pitch_deg when the frame was taken")
    w.add_argument("--extractor-id", required=True)
    w.add_argument("--kind", required=True, choices=["deterministic", "vlm", "llm"])
    w.add_argument("--model", default="")
    w.add_argument("--out", required=True)
    args = ap.parse_args()
    return {"designer": cmd_designer, "answerer": cmd_answerer, "wrap-observations": cmd_wrap}[args.cmd](args)


if __name__ == "__main__":
    sys.exit(main())
