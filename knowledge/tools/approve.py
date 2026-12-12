#!/usr/bin/env python3
"""Human approval of a recorded run: prompt + program + LTLf clauses + trace -> runtime/records/<id>.json

    python knowledge/tools/approve.py list
        recorded runs (runtime/traces/run-*.jsonl) that have no record yet
    python knowledge/tools/approve.py review RUN_ID --by NAME [--suggest] [--lang tr] [--program-file F] [--prompt TEXT]
        show the run, collect LTLf clauses (typed by you, or proposed by the LLM with --suggest and then
        accepted / replaced), evaluate them and every active restriction on the trace, then approve or reject.
        Rejected records are kept too: they are the correction examples.

--program-file replaces the program with a corrected one (validated by the DSL compiler); the record then says
'edited' and keeps the model's original, and it has no trace (the corrected program was not run).
--prompt is only needed when the run has no .meta.json sidecar.
--by is required on purpose: the name ends up in a file that goes into git.

Nothing here has been run yet.
"""
import argparse
import ast
import hashlib
import json
import re
import sys
from pathlib import Path

import run_agents as ra          # also puts the project root and knowledge/ on sys.path
import ltlf_eval
import validate
import robot_dsl
from trace_recorder import program_objects

K = ra.KNOWLEDGE_DIR
TRACE_DIR = K / "runtime" / "traces"
RECORD_DIR = K / "runtime" / "records"
ATOMS_PATH = K / "runtime" / "atoms" / "atoms.core.json"
SOURCES = {"LLM": "llm", "kural": "rule", "ham": "raw"}
ROLES = ("goal", "safety", "ordering", "precondition", "postcondition", "invariant")
REASONS = ("wrong_program", "wrong_formula", "unsafe", "violates_decision", "inefficient", "other")


def recorded_runs():
    done = set()
    for p in RECORD_DIR.glob("*.json"):
        try:
            trace = (ra.load_json(p).get("execution") or {}).get("trace") or {}
        except (OSError, json.JSONDecodeError):
            continue
        done.add(Path(trace.get("path", "")).stem)
    return done


def read_meta(run_id):
    p = TRACE_DIR / f"{run_id}.meta.json"
    return ra.load_json(p) if p.exists() else {}


def cmd_list(_args):
    done = recorded_runs()
    runs = [p for p in sorted(TRACE_DIR.glob("run-*.jsonl")) if p.stem not in done]
    if not runs:
        print("no unreviewed runs")
    for p in runs:
        meta = read_meta(p.stem)
        print(f"{p.stem}  {meta.get('outcome', '?'):<11} {meta.get('prompt', '(no sidecar)')[:70]}")
    return 0


def make_clause(index, cid, role, nl, formula):
    """-> (clause, note). clause is None when it is invalid; note is then the reason."""
    formula = (formula or "").strip()
    if not re.fullmatch(r"[a-z][a-z0-9_]*", cid or ""):
        return None, "id must be lower-case snake_case"
    if role not in ROLES:
        return None, f"role must be one of {', '.join(ROLES)}"
    if not (nl or "").strip():
        return None, "the plain-English meaning is required"
    try:
        atoms = sorted(ltlf_eval.atoms_of(ltlf_eval.parse(formula)))
    except ltlf_eval.LtlfError as e:
        return None, f"formula does not parse: {e}"
    notes = []
    for a in atoms:
        atom = validate.lookup_atom(index, a)
        if atom is None:
            return None, f"atom '{a}' is not in the atom dictionary"
        if atom["status"] != "implemented":
            notes.append(f"atom '{a}' is {atom['status']}")
    clause = {"id": cid, "role": role, "nl": nl.strip(),
              "ltlf": {"syntax": "ltlf-v1", "formula": formula, "atoms": atoms}}
    return clause, "; ".join(notes)


def enter_clauses(index, clauses):
    out = list(clauses)
    while True:
        cid = input("clause id (empty = done): ").strip()
        if not cid:
            return out
        role = input(f"role [{'/'.join(ROLES)}] (goal): ").strip() or "goal"
        nl = input("meaning in plain English: ")
        formula = input("LTLf formula: ")
        clause, note = make_clause(index, cid, role, nl, formula)
        if clause is None:
            print("  not accepted:", note)
            continue
        if note:
            print("  note:", note, "(it cannot be checked on a trace yet)")
        out.append(clause)


def suggest(index, prompt, program, explanation, atoms_doc, decisions, objects):
    ctx = {"prompt": prompt, "program": program, "explanation": explanation, "objects": ", ".join(objects) or "none",
           "atoms": [{"name": a["name"], "description": a["description"], "status": a["status"]}
                     for a in atoms_doc["atoms"]],
           "decisions": [{"id": d["id"], "kind": d["kind"],
                          "statement_en": d["statement"].get("en") or d["statement"]["original"]} for d in decisions]}
    text, model = ra.ask(ra.render("ltlf.poml", ctx))
    reply = ra.parse_json(text)
    items = reply.get("clauses", []) if isinstance(reply, dict) else reply
    clauses = []
    for it in items:
        clause, note = make_clause(index, it.get("id", ""), it.get("role", "goal"), it.get("nl", ""),
                                   it.get("formula", ""))
        if clause is None:
            print("  dropped a suggested clause:", note, "|", it)
        else:
            clauses.append(clause)
    if isinstance(reply, dict):
        if reply.get("missing_atoms"):
            print("  the model needed atoms that are not implemented:", reply["missing_atoms"])
        if reply.get("notes"):
            print("  model notes:", reply["notes"])
    return clauses, model


def evaluate(clauses, states):
    results = []
    for c in clauses:
        r = ltlf_eval.check(c["ltlf"]["formula"], states)
        item = {"clause_id": c["id"], "verdict": r["verdict"], "evaluated_with": "tools/ltlf_eval.py"}
        if "first_violation_step" in r:
            item["first_violation_step"] = r["first_violation_step"]
        print(f"  {c['id']:<24} {r['verdict']:<13} {r.get('reason', '')}"
              + (f" (first violation at step {r['first_violation_step']})" if "first_violation_step" in r else ""))
        results.append(item)
    return results


def evaluate_restrictions(decisions, states):
    results = []
    for d in decisions:
        if d["kind"] != "restriction":
            continue
        try:
            r = ltlf_eval.check(d["formal"]["clause"]["ltlf"]["formula"], states)
        except ltlf_eval.LtlfError:
            r = {"verdict": "undetermined"}
        item = {"decision_ref": {"id": d["id"]}, "verdict": r["verdict"]}
        if "first_violation_step" in r:
            item["first_violation_step"] = r["first_violation_step"]
        print(f"  restriction {d['id']:<28} {r['verdict']:<13} {r.get('reason', '')}")
        results.append((d, item))
    return results


def cmd_review(args):
    run_id = args.run_id
    trace_path = TRACE_DIR / f"{run_id}.jsonl"
    if not trace_path.exists():
        print(f"no trace {trace_path}")
        return 1
    rec_id = run_id.replace("run-", "rec-", 1)
    rec_path = RECORD_DIR / f"{rec_id}.json"
    if rec_path.exists():
        print(f"{rec_path} already exists (records are append-only; reviewing twice needs a new revision)")
        return 1

    meta = read_meta(run_id)
    header, steps, end = ltlf_eval.read_trace(trace_path)
    states = [s["atoms"] for s in steps]
    original_program = meta.get("program", "")
    prompt = args.prompt or meta.get("prompt", "")
    program, program_changed = original_program, False
    if args.program_file:
        program, program_changed = Path(args.program_file).read_text(encoding="utf-8").strip("\n"), True
    if not prompt or not program:
        print("this run has no .meta.json sidecar: give --prompt and --program-file")
        return 1
    try:
        tree = robot_dsl.compile_program(program)
    except robot_dsl.ProgramError as e:
        print("the program does not compile:", e)
        return 1
    explanation = ["  " * it["depth"] + it["text"] for it in robot_dsl.explain_program(tree)]

    print(f"\nRUN      {run_id}  ({end.get('outcome', '?')}, {len(steps)} trace steps)")
    print(f"PROMPT   {prompt}")
    print(f"SOURCE   {meta.get('source', '?')}  {meta.get('gen_info', '')}")
    print("PROGRAM" + ("  (EDITED by you)" if program_changed else ""))
    print("\n".join("    " + line for line in program.splitlines()))
    print("MEANING")
    print("\n".join("    " + line for line in explanation))
    if meta.get("notes"):
        print("ROBOT NOTES", meta["notes"])
    if meta.get("error"):
        print("ERROR    ", meta["error"])

    atoms_doc = ra.load_json(ATOMS_PATH)
    index = validate.atom_index(atoms_doc)
    decisions = [d for _, d in ra.load_dir("runtime/human_decisions/*.json") if d["status"] == "active"]
    objects = program_objects(tree)

    suggested = []
    clauses = []
    if args.suggest:
        suggested, _model = suggest(index, prompt, program, explanation, atoms_doc, decisions, objects)
        print("\nSUGGESTED CLAUSES")
        for c in suggested:
            print(f"  [{c['role']}] {c['id']}: {c['nl']}\n      {c['ltlf']['formula']}")
        answer = input("accept them as they are? [y = accept / n = start empty / e = keep and add]: ").strip().lower()
        if answer == "y":
            clauses = list(suggested)
        elif answer == "e":
            clauses = enter_clauses(index, suggested)
    else:
        print("\nWrite the LTLf clauses (see knowledge/docs/ltlf-syntax.md; atoms are in runtime/atoms/atoms.core.json).")
    if not args.suggest or answer not in ("y", "e"):
        clauses = enter_clauses(index, [])

    print("\nCLAUSES ON THE TRACE")
    ltlf_results = evaluate(clauses, states) if clauses else []
    print("RESTRICTIONS IN FORCE" if decisions else "no active human decisions")
    restr = evaluate_restrictions(decisions, states)

    choice = ""
    while choice not in ("a", "r"):
        choice = input("\napprove or reject? [a/r]: ").strip().lower()
    approved = choice == "a"
    if approved and not clauses:
        print("an approved record needs at least one LTLf clause: switching to reject")
        approved = False
    hard_violation = [d["id"] for d, item in restr
                      if item["verdict"] == "violated" and d["enforcement"]["mode"] == "hard"]
    if approved and hard_violation:
        print("this run violated hard restriction(s):", hard_violation)
        if input("approve anyway? type 'yes': ").strip() != "yes":
            approved = False
    comment = input("comment (optional): ").strip()
    reasons = []
    if not approved:
        raw = input(f"reason codes, comma separated [{', '.join(REASONS)}] (optional): ")
        reasons = [r.strip() for r in raw.split(",") if r.strip() in REASONS]

    suggested_formulas = [(c["id"], c["ltlf"]["formula"]) for c in suggested]
    final_formulas = [(c["id"], c["ltlf"]["formula"]) for c in clauses]
    edited = program_changed or bool(suggested and suggested_formulas != final_formulas)

    gen = {"source": SOURCES.get(meta.get("source", ""), "human")}
    info = meta.get("gen_info", "")
    if gen["source"] == "llm" and info:
        gen["model"] = info.split(" | ")[0].strip()
        m = re.search(r"(\d+) deneme", info)
        gen["attempts"] = int(m.group(1)) if m else 1
        m = re.search(r"([\d.]+) sn", info)
        if m:
            gen["latency_s"] = float(m.group(1))

    robot_ref = ra.robot_ref() or atoms_doc["robot_ref"]
    record = {
        "schema_version": ra.SCHEMA_VERSION, "id": rec_id, "revision": 1, "created_at": ra.now_iso(),
        "status": "approved" if approved else "rejected",
        "prompt": {"text": prompt, "lang": args.lang},
        "program": {"code": program, "robot_ref": robot_ref,
                    "ast_hash": "sha256:" + hashlib.sha256(ast.dump(tree).encode("utf-8")).hexdigest(),
                    "explanation": explanation},
        "ltlf_clauses": clauses,
        "generation": gen,
        "approval": {"decision": "approved" if approved else "rejected", "edited": edited,
                     "decided_by": args.by, "decided_at": ra.now_iso(),
                     **({"comment": comment} if comment else {}), **({"reason_codes": reasons} if reasons else {})},
        "context": {"robot_ref": robot_ref, "atoms_ref": {"id": atoms_doc["id"], "version": atoms_doc["version"]},
                    "decisions_in_force": [{"id": d["id"]} for d in decisions],
                    **({"clock": {"time_of_day": header["time_of_day"]}} if header.get("time_of_day") else {})},
    }
    if edited:
        record["llm_original"] = {"program": original_program or program,
                                  **({"ltlf_clauses": suggested} if suggested else {})}
    if program_changed:
        record["execution"] = {"outcome": "not_run"}
    else:
        record["execution"] = {"outcome": end.get("outcome", "finished"),
                               "trace": {"path": f"runtime/traces/{run_id}.jsonl",
                                         "hash": validate.file_hash(trace_path)},
                               "notes": meta.get("notes", []),
                               **({"error": meta["error"]} if meta.get("error") else {}),
                               **({"ltlf_results": ltlf_results} if ltlf_results else {}),
                               **({"restriction_results": [i for _, i in restr]} if restr else {})}

    errors = ra.schema_errors("record", record)
    if errors:
        print("the record is not schema-valid (a bug in this tool?):")
        print("\n".join("  - " + e for e in errors[:20]))
        return 1
    ra.write_json(rec_path, record)
    print(f"\nsaved {rec_path}  ({record['status']}{', edited' if edited else ''})")
    print("run: python knowledge/validate.py --all")
    return 0


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("list")
    r = sub.add_parser("review")
    r.add_argument("run_id")
    r.add_argument("--by", required=True, help="who approves (written into the record)")
    r.add_argument("--lang", default="tr", help="language of the prompt (default tr)")
    r.add_argument("--suggest", action="store_true", help="let the LLM propose the LTLf clauses")
    r.add_argument("--program-file", default="")
    r.add_argument("--prompt", default="")
    args = ap.parse_args()
    try:
        return {"list": cmd_list, "review": cmd_review}[args.cmd](args)
    except (EOFError, KeyboardInterrupt):
        print("\naborted, nothing written")
        return 1


if __name__ == "__main__":
    sys.exit(main())
