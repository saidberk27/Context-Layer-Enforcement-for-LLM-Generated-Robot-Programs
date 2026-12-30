"""LTLf subagent: command + program -> LTLf clauses a human can approve.

It sits next to the environment agents (designer, extractor, answerer; see run_agents.py) and works in stages:

  1. COMPILER  (always; tools/ltlf_compiler.py, deterministic, no model). The program is translated into clauses:
               what the program does. Nothing is invented.
  2. SPEC      (optional, use_llm=True; tools/ltlf_spec.py, prompts/ltlf_spec.md). A model reads ONLY the command, not
               the program, and writes what was asked, so the two sides are independent.
  3. CROSS-CHECK (no model; tools/ltlf_spec.py). For every clause of the command's spec: do the program's compiled
               clauses guarantee it? 'covered' = yes (checked on all bounded traces); 'not_covered' = no, with a
               counterexample run (the program may end without doing what was asked). Clauses that are not covered
               are added to the proposal (id prefix 'cmd_', origin 'command') so the human decides.
  4. HARNESS   (no model). Every model clause is parsed and its atoms are looked up in the atom dictionary.
               Nothing is accepted here: a human approves the result (tools/approve.py).

The result is a plain dict (see run()). A model failure never loses the compiled clauses: it ends up in `llm_error`.
Nothing here has been run against a real model yet.
"""
import re

import run_agents as ra          # puts the project root and knowledge/ on sys.path
import ltlf_compiler
import ltlf_eval
import ltlf_spec
import robot_dsl
import validate

ROLES = ltlf_spec.ROLES


def make_clause(index, cid, role, nl, formula):
    """-> (clause, note). clause is None when it is invalid; note is then the reason.
    index: validate.atom_index(atom dictionary)."""
    return ltlf_spec.make_clause(lambda name: validate.lookup_atom(index, name), cid, role, nl, formula)


def _canon(formula):
    return re.sub(r"\s+", "", formula)


def _unenforceable(index, clauses):
    out = {}
    for c in clauses:
        bad = []
        for a in c["ltlf"]["atoms"]:
            atom = validate.lookup_atom(index, a)
            if atom is None or atom["status"] != "implemented":
                bad.append(a)
        if bad:
            out[c["id"]] = bad
    return out


def _review(proposal, prompt, atoms_doc, decisions, dry_run):
    """Stages 2-4. Fills `proposal` in place; raises on model failure (run() catches it)."""
    if dry_run:
        ra.show(ltlf_spec.build_messages(prompt, atoms_doc, decisions))
        proposal["dry_run"] = True
        return
    spec = ltlf_spec.independent_spec(prompt, atoms_doc, decisions)
    proposal["model"] = spec["model"]
    proposal["llm_notes"] = spec["notes"]
    proposal["llm_missing_atoms"] = spec["missing_atoms"]
    proposal["dropped"] += spec["dropped"]

    compiled = list(proposal["clauses"])
    checks = ltlf_spec.cross_check(compiled, spec["clauses"])
    taken = {c["id"] for c in compiled}
    seen = {_canon(c["ltlf"]["formula"]) for c in compiled}
    for clause, check in zip(spec["clauses"], checks):
        entry = {"clause": clause, "check": check, "added_as": ""}
        if check["status"] != "covered" and _canon(clause["ltlf"]["formula"]) not in seen:
            cid = ("cmd_" + clause["id"])[:90]
            if cid not in taken:
                added = dict(clause, id=cid)
                proposal["clauses"].append(added)
                proposal["origins"][cid] = "command"
                taken.add(cid)
                seen.add(_canon(clause["ltlf"]["formula"]))
                entry["added_as"] = cid
        proposal["spec"].append(entry)


def run(prompt, program, atoms_doc, decisions=(), use_llm=False, index=None, dry_run=False):
    """Command + program -> proposal. Raises robot_dsl.ProgramError when the program does not compile.

    prompt     the user's command (any language)
    program    DSL text
    atoms_doc  runtime/atoms/atoms.core.json as a dict
    decisions  ACTIVE human_decision documents (shown to the model so it does not restate them)
    use_llm    False: compiler only (offline).  True: also the command's own spec and the cross-check
    dry_run    with use_llm: print the rendered spec prompt and call no model

    -> {"clauses": [ltlf_clause], "origins": {id: "compiler"|"command"}, "unenforceable": {id: [atoms]},
        "spec": [{"clause", "check": {clause_id, status, ...}, "added_as"}], "notes": [...], "warnings": [...],
        "objects": [...], "recorded_objects": [...], "unrecorded_objects": [...], "explanation": [...],
        "model": "", "llm_error": "", "llm_notes": "", "llm_missing_atoms": [...],
        "dropped": [{id, reason, formula}], "compiler_version": "x.y.z"}"""
    tree = robot_dsl.compile_program(program)
    index = index or validate.atom_index(atoms_doc)
    explanation = ["  " * it["depth"] + it["text"] for it in robot_dsl.explain_program(tree)]
    comp = ltlf_compiler.compile_tree(tree, atoms_doc)
    try:
        from trace_recorder import program_objects     # what the trace recorder will actually record
        recorded = list(program_objects(tree))
    except Exception:
        recorded = list(comp["objects"])
    proposal = {
        "clauses": list(comp["clauses"]),
        "origins": {c["id"]: "compiler" for c in comp["clauses"]},
        "unenforceable": {}, "spec": [], "notes": list(comp["notes"]), "warnings": list(comp["warnings"]),
        "objects": comp["objects"], "recorded_objects": recorded,
        "unrecorded_objects": [o for o in comp["objects"] if o not in recorded],
        "explanation": explanation, "model": "", "llm_error": "", "llm_notes": "", "llm_missing_atoms": [],
        "dropped": [], "compiler_version": ltlf_compiler.COMPILER_VERSION,
    }
    if use_llm:
        try:
            _review(proposal, prompt, atoms_doc, list(decisions), dry_run)
        except (Exception, SystemExit) as e:        # llm_client errors, bad replies, exit() calls
            proposal["llm_error"] = str(e) or type(e).__name__
            proposal["model"] = ""
    proposal["unenforceable"] = _unenforceable(index, proposal["clauses"])
    return proposal


def print_proposal(p):
    n_prog = sum(1 for v in p["origins"].values() if v == "compiler")
    n_cmd = sum(1 for v in p["origins"].values() if v == "command")
    print(f"compiler {p['compiler_version']}: {n_prog} clause(s) from the program"
          + (f"; {n_cmd} more from the command (model {p['model']}), not guaranteed by the program" if p["model"] else ""))
    for c in p["clauses"]:
        print(f"  [{c['role']}] {c['id']}  ({p['origins'].get(c['id'], '?')})")
        print(f"      {c['ltlf']['formula']}")
        print(f"      {c['nl']}")
        if c["id"] in p["unenforceable"]:
            print(f"      cannot be checked on a trace yet: atoms {p['unenforceable'][c['id']]} are not implemented")
    if not p["clauses"]:
        print("  (none: the program has no effect the atom dictionary can express)")
    if p["spec"]:
        print("COMMAND vs PROGRAM (what the command asks, checked against the program's clauses)")
        for s in p["spec"]:
            mark = {"covered": "ok  ", "not_covered": "DIFF", "unchecked": "??  "}[s["check"]["status"]]
            print(f"  {mark} {s['clause']['ltlf']['formula']}")
            print(f"       {s['clause']['nl']}")
            print(f"       {ltlf_spec.describe(s['check'])}")
    for n in p["notes"]:
        print("  note    ", n)
    for w in p["warnings"]:
        print("  warning ", w)
    if p["unrecorded_objects"]:
        print("  warning  the trace will not record atoms for", p["unrecorded_objects"],
              "(the program does not name them as a literal first argument): clauses about them come out 'undetermined'")
    for d in p["dropped"]:
        print(f"  dropped a model clause '{d['id']}': {d['reason']}")
    if p["llm_missing_atoms"]:
        print("  the model needed atoms that do not exist or are not implemented:", p["llm_missing_atoms"])
    if p["llm_notes"]:
        print("  model notes:", p["llm_notes"])
    if p["llm_error"]:
        print("  the command's own spec failed, compiled clauses only:", p["llm_error"])
