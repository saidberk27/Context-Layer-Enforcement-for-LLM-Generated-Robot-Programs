"""Independent LTLf specification of a command, and its cross-check against compiled clauses.

The LTLf compiler (ltlf_compiler.py) states what a PROGRAM does. That cannot reveal a wrong program: the formula
of a program that picks up the wrong object is just as consistent with that program. This module adds the other
side: a model reads only the COMMAND (never the program) and writes what was asked, and a checker then asks, for
every such clause, whether the program's compiled clauses guarantee it.

    independent_spec(command, atoms_doc, decisions)  -> {"clauses", "dropped", "missing_atoms", "notes", "model"}
    cross_check(compiled_clauses, spec_clauses)      -> [{"clause_id", "status", ...}]

cross_check enumerates every trace up to a bounded length over the atoms involved and looks for one that satisfies
all related compiled clauses but violates the spec clause:
    status 'covered'     none exists up to max_len steps: the program's clauses imply the spec clause
    status 'not_covered' a counterexample is given (list of steps, each the atoms that are true): the program may
                         end without doing what the command asked (wrong object, forgotten step, goal only
                         conditional ...)
    status 'unchecked'   too many atoms to enumerate
Atoms are treated as independent except that the gripper cannot be empty and full at once.

Only standard library + ltlf_eval + ltlf_compiler + llm_client, so it also runs inside the simulation (no poml,
no jsonschema); the prompt is the plain template prompts/ltlf_spec.md.
"""
import itertools
import json
import re

import ltlf_compiler
import ltlf_eval

TEMPLATE_PATH = ltlf_compiler.KNOWLEDGE_DIR / "prompts" / "ltlf_spec.md"
ROLES = ("goal", "safety", "ordering", "precondition", "postcondition", "invariant")
MAX_TRACES = 60000      # traces enumerated per spec clause
MAX_LEN = 5             # longest trace tried
# the detector's classes (same list as the LLM system prompt in ai_control.py)
CLASSES = ("Sofa ArmChair Chair CoffeeTable SideTable DiningTable Desk TVStand Television Bed Dresser Drawer Shelf "
           "FloorLamp HousePlant RemoteControl Laptop Book Vase Pillow Box Cup Mug Bowl KeyChain Statue Painting")


def parse_json(text):
    fenced = re.search(r"```[a-zA-Z0-9]*\s*\n(.*?)```", text, re.S)
    if fenced:
        text = fenced.group(1)
    starts = [i for i in (text.find("{"), text.find("[")) if i >= 0]
    if not starts:
        raise ValueError("no JSON found in the reply")
    value, _ = json.JSONDecoder().raw_decode(text[min(starts):])
    return value


def make_clause(lookup, cid, role, nl, formula):
    """-> (clause, note); clause is None when invalid (note = reason). lookup: atom name -> atom dict | None."""
    formula = (formula or "").strip()
    if not re.fullmatch(r"[a-z][a-z0-9_]*", cid or ""):
        return None, "id must be lower-case snake_case"
    if role not in ROLES:
        return None, f"role must be one of {', '.join(ROLES)}"
    if not (nl or "").strip():
        return None, "the plain-English meaning is required"
    if len(formula) > ltlf_compiler.MAX_FORMULA:
        return None, f"formula is longer than {ltlf_compiler.MAX_FORMULA} characters"
    try:
        atoms = sorted(ltlf_eval.atoms_of(ltlf_eval.parse(formula)))
    except ltlf_eval.LtlfError as e:
        return None, f"formula does not parse: {e}"
    notes = []
    for a in atoms:
        atom = lookup(a)
        if atom is None:
            return None, f"atom '{a}' is not in the atom dictionary"
        if atom["status"] != "implemented":
            notes.append(f"atom '{a}' is {atom['status']}")
    return ({"id": cid, "role": role, "nl": nl.strip(),
             "ltlf": {"syntax": "ltlf-v1", "formula": formula, "atoms": atoms}}, "; ".join(notes))


def build_messages(command, atoms_doc, decisions=()):
    text = TEMPLATE_PATH.read_text(encoding="utf-8")
    atoms = "\n".join(f"- {a['name']} [{a['status']}]: {a['description']}" for a in atoms_doc["atoms"])
    rules = "\n".join(f"- [{d['id']}] {d['kind']}: {d['statement'].get('en') or d['statement']['original']}"
                      for d in decisions) or "(none)"
    text = text.replace("{{classes}}", CLASSES).replace("{{atoms}}", atoms).replace("{{decisions}}", rules)
    return [{"role": "system", "content": text}, {"role": "user", "content": "Command: " + command}]


def independent_spec(command, atoms_doc, decisions=(), chat=None):
    """Ask the model for the LTLf clauses of the command alone. Raises llm_client.LLMError / ValueError on failure.
    chat: messages -> reply text (default llm_client.chat)."""
    import llm_client
    text = (chat or llm_client.chat)(build_messages(command, atoms_doc, decisions))
    reply = parse_json(text)
    if isinstance(reply, dict):
        items, notes = reply.get("clauses", []), str(reply.get("notes", "") or "")
        missing = [str(a) for a in reply.get("missing_atoms", []) if isinstance(a, str)]
    elif isinstance(reply, list):
        items, notes, missing = reply, "", []
    else:
        raise ValueError("the reply is neither a JSON object nor a JSON array")
    lookup = ltlf_compiler.AtomIndex(atoms_doc).lookup
    clauses, dropped, ids = [], [], set()
    for it in items if isinstance(items, list) else []:
        if not isinstance(it, dict):
            continue
        cid = it.get("id", "")
        clause, note = make_clause(lookup, cid, it.get("role", "goal"), it.get("nl", ""), it.get("formula", ""))
        if clause is None:
            dropped.append({"id": cid, "reason": note, "formula": it.get("formula", "")})
        elif cid in ids:
            dropped.append({"id": cid, "reason": "the id is used twice", "formula": clause["ltlf"]["formula"]})
        else:
            ids.add(cid)
            clauses.append(clause)
    model = llm_client.model_name() if chat is None else "custom"
    return {"clauses": clauses, "dropped": dropped, "missing_atoms": missing, "notes": notes, "model": model}


# --------------------------------------------------------------------------------------
# cross-check
# --------------------------------------------------------------------------------------
def _valid_states(atoms):
    """Every assignment of the atoms that the robot can actually be in."""
    specific = [a for a in atoms if a.startswith("holding_") and a not in ("holding_nothing", "holding_anything")]
    out = []
    for bits in range(1 << len(atoms)):
        s = {a: bool(bits >> i & 1) for i, a in enumerate(atoms)}
        holds = any(s[a] for a in specific) or s.get("holding_anything", False)
        if s.get("holding_nothing") and holds:
            continue                                    # empty and full at once
        if s.get("holding_anything") is False and any(s[a] for a in specific):
            continue                                    # holds a named object but "holds something" is false
        out.append(s)
    return out


def _check_one(spec, compiled, asts):
    spec_atoms = set(spec["ltlf"]["atoms"])
    atoms, related, changed = set(spec_atoms), [], True
    while changed:                                      # compiled clauses that share atoms, transitively
        changed = False
        for c in compiled:
            if c not in related and atoms & set(c["ltlf"]["atoms"]):
                related.append(c)
                atoms |= set(c["ltlf"]["atoms"])
                changed = True
    out = {"clause_id": spec["id"], "related": [c["id"] for c in related]}
    states = _valid_states(sorted(atoms))
    n = len(states)
    max_len = 0
    for length in range(1, MAX_LEN + 1):
        if n == 0 or n ** length > MAX_TRACES:
            break
        max_len = length
    if max_len == 0:
        return {**out, "status": "unchecked", "reason": f"too many atoms ({len(atoms)}) to enumerate traces"}
    spec_ast = ltlf_eval.parse(spec["ltlf"]["formula"])
    prog = [asts[c["id"]] for c in related]
    for length in range(1, max_len + 1):
        for idx in itertools.product(range(n), repeat=length):
            trace = [states[i] for i in idx]
            if all(ltlf_eval._vec(p, trace)[0] for p in prog) and not ltlf_eval._vec(spec_ast, trace)[0]:
                return {**out, "status": "not_covered",
                        "counterexample": [sorted(a for a, v in s.items() if v) for s in trace]}
    return {**out, "status": "covered", "max_len": max_len}


def cross_check(compiled, spec_clauses):
    """Does the conjunction of the (related) compiled clauses imply every spec clause? -> one dict per spec clause."""
    asts = {}
    for c in compiled:
        try:
            asts[c["id"]] = ltlf_eval.parse(c["ltlf"]["formula"])
        except ltlf_eval.LtlfError:
            continue
    usable = [c for c in compiled if c["id"] in asts]
    results = []
    for spec in spec_clauses:
        try:
            results.append(_check_one(spec, usable, asts))
        except Exception as e:      # a bug must not hide the other results
            results.append({"clause_id": spec["id"], "status": "unchecked", "related": [],
                            "reason": f"{type(e).__name__}: {e}"})
    return results


def selftest():
    """python knowledge/tools/ltlf_spec.py --selftest  (no model involved)"""
    def spec(formula):
        return {"id": "s", "role": "goal", "nl": "x",
                "ltlf": {"syntax": "ltlf-v1", "formula": formula,
                         "atoms": sorted(ltlf_eval.atoms_of(ltlf_eval.parse(formula)))}}

    cases = [
        ("program picks the asked object", 'pick_up("Cup")', "F holding_cup", "covered"),
        ("program picks another object", 'pick_up("Cup")', "F holding_remotecontrol", "not_covered"),
        ("goal only conditional", 'if pick_up("Cup"):\n    put_on("Table")', "F holding_cup", "not_covered"),
        ("order is kept", 'pick_up("Cup")\nput_on("Table")',
         "F (holding_cup & F (near_table & holding_nothing))", "covered"),
    ]
    import robot_dsl
    bad = 0
    for label, code, formula, expected in cases:
        compiled = ltlf_compiler.compile_text(code)["clauses"]
        got = cross_check(compiled, [spec(formula)])[0]["status"]
        if got != expected:
            bad += 1
            print(f"FAIL  {label}: expected {expected}, got {got}")
    print(f"{len(cases) - bad}/{len(cases)} checks passed" if bad else f"all {len(cases)} checks passed")
    return 1 if bad else 0


def describe(check):
    """One line for a cross-check result."""
    if check["status"] == "covered":
        return f"covered by the program's clauses (checked up to {check['max_len']} steps)"
    if check["status"] == "not_covered":
        steps = " -> ".join("{" + ", ".join(s) + "}" if s else "{}" for s in check["counterexample"])
        return f"NOT guaranteed by the program: the program's clauses allow {steps}"
    return "not checked: " + check.get("reason", "?")


if __name__ == "__main__":
    import sys
    sys.exit(selftest() if "--selftest" in sys.argv[1:] else print(__doc__) or 2)
