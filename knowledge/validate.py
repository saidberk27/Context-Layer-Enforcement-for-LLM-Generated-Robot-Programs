#!/usr/bin/env python3
"""Validate knowledge-layer documents against their JSON Schemas, and across files.

Usage:
    python knowledge/validate.py --all
        schema-check every schema, validate every data file found under knowledge/ against its
        schema, then run the cross-file checks. This is the command to run after any change.
    python knowledge/validate.py --schemas
        check that every schema in knowledge/schema/ is itself a valid JSON Schema
    python knowledge/validate.py --cross
        only the cross-file checks (refs resolve and hashes match, atoms exist in their dictionary,
        trace shape, template slots, prior parents, question ids, ...)
    python knowledge/validate.py <schema> <file> [<file> ...]
        <schema>: robot | record | atoms | trace | template | human_decision |
                  env_questions | env_prior | env_observation | env_answer | env_envelope
        *.jsonl = one document per line, anything else = one JSON document

Every LTLf object is also checked: balanced parentheses, and the declared 'atoms' list equals the atoms
used in 'formula'.

Exit code 0 = no errors (warnings do not count), 1 = errors, 2 = bad usage.
Needs: pip install "jsonschema>=4.18"
"""
import copy
import hashlib
import json
import re
import sys
from pathlib import Path

from jsonschema import Draft202012Validator
from referencing import Registry, Resource
from referencing.jsonschema import DRAFT202012

KNOWLEDGE_DIR = Path(__file__).resolve().parent
SCHEMA_DIR = KNOWLEDGE_DIR / "schema"
SUFFIX = ".schema.json"
ATOM_RE = re.compile(r"(?<![A-Za-z0-9_])[a-z](?:[a-z0-9_]|\{[a-z][a-z0-9_]*\})*")
RESERVED = {"last", "true", "false"}

# Which schema a data file is validated against (glob relative to knowledge/).
RULES = [
    ("robot/robot.json", "robot"),
    ("runtime/atoms/*.json", "atoms"),
    ("runtime/records/*.json", "record"),
    ("examples/record_*.json", "record"),
    ("runtime/traces/*.jsonl", "trace"),
    ("examples/trace_*.jsonl", "trace"),
    ("runtime/templates/*.json", "template"),
    ("runtime/human_decisions/*.json", "human_decision"),
    ("examples/human_decisions/*.json", "human_decision"),
    ("environment/questions/*.json", "env_questions"),
    ("environment/priors/*.json", "env_prior"),
    ("environment/observations/**/*.jsonl", "env_observation"),
    ("environment/ontologies/*.json", "env_envelope"),
]


# --------------------------------------------------------------------------------------
# schema validation
# --------------------------------------------------------------------------------------
def load_schemas():
    return {p.name[:-len(SUFFIX)]: json.loads(p.read_text(encoding="utf-8"))
            for p in sorted(SCHEMA_DIR.glob("*" + SUFFIX))}


def make_registry(schemas):
    return Registry().with_resources(
        [(s["$id"], Resource.from_contents(s, default_specification=DRAFT202012))
         for s in schemas.values()])


def ltlf_problems(node, path=""):
    """Walk a document; check every LTLf object ({syntax, formula, atoms})."""
    out = []
    if isinstance(node, dict):
        if {"syntax", "formula", "atoms"} <= node.keys() and isinstance(node["formula"], str):
            formula = node["formula"]
            depth = 0
            for ch in formula:
                depth += (ch == "(") - (ch == ")")
                if depth < 0:
                    break
            if depth != 0:
                out.append(f"{path or '/'}: unbalanced parentheses in formula")
            used = {a for a in ATOM_RE.findall(formula) if a not in RESERVED}
            declared = set(node["atoms"]) if isinstance(node["atoms"], list) else set()
            if used - declared:
                out.append(f"{path or '/'}: atoms used but not declared: {sorted(used - declared)}")
            if declared - used:
                out.append(f"{path or '/'}: atoms declared but not used: {sorted(declared - used)}")
        for key, value in node.items():
            out += ltlf_problems(value, f"{path}/{key}")
    elif isinstance(node, list):
        for i, value in enumerate(node):
            out += ltlf_problems(value, f"{path}/{i}")
    return out


def read_documents(path):
    """-> [(label, document)]"""
    text = Path(path).read_text(encoding="utf-8")
    if str(path).endswith(".jsonl"):
        docs = []
        for n, line in enumerate(text.splitlines(), 1):
            if line.strip():
                docs.append((f"line {n}", json.loads(line)))
        return docs
    return [("document", json.loads(text))]


def check_schemas(schemas):
    bad = 0
    for name, schema in schemas.items():
        try:
            Draft202012Validator.check_schema(schema)
            print(f"ok    schema {name}")
        except Exception as e:     # SchemaError
            bad += 1
            print(f"FAIL  schema {name}: {getattr(e, 'message', e)}")
    return bad


def check_files(schemas, name, files):
    if name not in schemas:
        print(f"unknown schema '{name}'. Choose from: {', '.join(schemas)}")
        return 1
    validator = Draft202012Validator(schemas[name], registry=make_registry(schemas),
                                     format_checker=Draft202012Validator.FORMAT_CHECKER)
    bad = 0
    for f in files:
        try:
            docs = read_documents(f)
        except (OSError, json.JSONDecodeError) as e:
            bad += 1
            print(f"FAIL  {f}: {e}")
            continue
        problems = []
        for label, doc in docs:
            for err in sorted(validator.iter_errors(doc), key=lambda e: str(list(e.absolute_path))):
                where = "/" + "/".join(str(p) for p in err.absolute_path)
                problems.append(f"{label} {where}: {err.message}")
            problems += [f"{label} {p}" for p in ltlf_problems(doc)]
        if problems:
            bad += 1
            print(f"FAIL  {f}")
            for p in problems[:40]:
                print("      " + p)
            if len(problems) > 40:
                print(f"      ... {len(problems) - 40} more")
        else:
            print(f"ok    {f}  ({len(docs)} document{'s' if len(docs) != 1 else ''})")
    return bad


# --------------------------------------------------------------------------------------
# cross-file checks
# --------------------------------------------------------------------------------------
def discover():
    found = []
    for pattern, schema in RULES:
        found += [(schema, p) for p in sorted(KNOWLEDGE_DIR.glob(pattern)) if p.is_file()]
    return found


def rel(path):
    return Path(path).relative_to(KNOWLEDGE_DIR).as_posix()


def canonical(obj):
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def content_hash(doc):
    """Same rule as tools/build_robot.py: without the volatile created_at / software.captured_at."""
    d = copy.deepcopy(doc)
    d.pop("created_at", None)
    if isinstance(d.get("software"), dict):
        d["software"].pop("captured_at", None)
    return "sha256:" + hashlib.sha256(canonical(d).encode("utf-8")).hexdigest()


def file_hash(path):
    return "sha256:" + hashlib.sha256(Path(path).read_bytes()).hexdigest()


REF_KEYS = {"robot_ref", "atoms_ref", "environment_ref", "record_ref", "question_bank_ref",
            "decision_ref", "ref"}
REF_LIST_KEYS = {"prior_refs", "decision_refs", "decisions_in_force", "supersedes", "derived_from"}


def find_refs(node, path=""):
    out = []
    if isinstance(node, dict):
        for key, value in node.items():
            p = f"{path}/{key}"
            if key in REF_KEYS and isinstance(value, dict) and "id" in value:
                out.append((p, value))
            elif key in REF_LIST_KEYS and isinstance(value, list):
                out += [(f"{p}/{i}", v) for i, v in enumerate(value) if isinstance(v, dict) and "id" in v]
            else:
                out += find_refs(value, p)
    elif isinstance(node, list):
        for i, value in enumerate(node):
            out += find_refs(value, f"{path}/{i}")
    return out


def atom_index(dictionary):
    exact, templates = {}, []
    for atom in dictionary.get("atoms", []):
        name = atom["name"]
        if "{" in name:
            pattern = re.sub(r"\\\{[a-z][a-z0-9_]*\\\}", "[a-z0-9_]+", re.escape(name))
            templates.append((re.compile("^" + pattern + "$"), atom))
        else:
            exact[name] = atom
    return exact, templates


def lookup_atom(index, name):
    exact, templates = index
    if name in exact:
        return exact[name]
    for rx, atom in templates:
        if rx.match(name):
            return atom
    return None


class Store:
    def __init__(self):
        self.single = []          # (schema, path, doc)
        self.lines = []           # (schema, path, [docs])
        self.by_id = {}           # id -> [(path, doc)]
        self.errors, self.warnings = [], []

    def error(self, path, msg):
        self.errors.append(f"{rel(path)}: {msg}")

    def warn(self, path, msg):
        self.warnings.append(f"{rel(path)}: {msg}")

    def resolve(self, ref):
        entries = self.by_id.get(ref.get("id"), [])
        if "version" in ref:
            entries = [e for e in entries if e[1].get("version") == ref["version"]]
        return entries[0] if entries else None

    def dictionary_for(self, ref):
        hit = self.resolve(ref) if isinstance(ref, dict) else None
        return atom_index(hit[1]) if hit and "atoms" in hit[1] else None


def load_store():
    store = Store()
    for schema, path in discover():
        try:
            docs = [d for _, d in read_documents(path)]
        except (OSError, json.JSONDecodeError) as e:
            store.error(path, f"cannot read ({e})")
            continue
        if path.suffix == ".jsonl":
            store.lines.append((schema, path, docs))
        else:
            doc = docs[0]
            store.single.append((schema, path, doc))
            if isinstance(doc, dict) and "id" in doc:
                store.by_id.setdefault(doc["id"], []).append((path, doc))
    return store


def check_ids_and_refs(store):
    for doc_id, entries in store.by_id.items():
        seen = {}
        for path, doc in entries:
            key = doc.get("version", "-")
            if key in seen:
                store.error(path, f"id '{doc_id}' version {key} is also defined in {rel(seen[key])}")
            seen[key] = path
    for schema, path, doc in store.single:
        for where, ref in find_refs(doc):
            hit = store.resolve(ref)
            if hit is None:
                store.error(path, f"{where}: unresolved reference to '{ref['id']}'"
                                  + (f" version {ref['version']}" if "version" in ref else "")
                                  + " (no such artifact under knowledge/; has it been generated?)")
            elif "hash" in ref and ref["hash"] != content_hash(hit[1]):
                store.error(path, f"{where}: hash of '{ref['id']}' no longer matches the artifact "
                                  f"(it changed after it was pinned)")


def check_doc(store, schema, path, doc):
    if schema == "robot":
        codes = {e["code"] for e in doc.get("error_taxonomy", [])}
        names = {p["name"] for p in doc["dsl"]["primitives"]}
        for p in doc["dsl"]["primitives"]:
            for code in p.get("failure_modes", []):
                if code not in codes:
                    store.error(path, f"primitive '{p['name']}' lists unknown failure mode '{code}'")
        for e in doc.get("error_taxonomy", []):
            for name in e["raised_by"]:
                if name != "*" and name not in names:
                    store.error(path, f"error '{e['code']}' is raised by unknown primitive '{name}'")
        docref = doc["dsl"].get("documentation")
        if docref:
            target = KNOWLEDGE_DIR / docref["path"]
            if not target.exists():
                store.error(path, f"documentation file {docref['path']} is missing")
            elif "hash" in docref and docref["hash"] != file_hash(target):
                store.error(path, f"{docref['path']} was edited after robot.json was built")

    elif schema == "record":
        clause_ids = [c["id"] for c in doc["ltlf_clauses"]]
        if len(set(clause_ids)) != len(clause_ids):
            store.error(path, "duplicate ltlf clause ids")
        execution = doc.get("execution", {})
        for res in execution.get("ltlf_results", []):
            if res["clause_id"] not in clause_ids:
                store.error(path, f"result for unknown clause '{res['clause_id']}'")
        trace = execution.get("trace")
        if trace and not (KNOWLEDGE_DIR / trace["path"]).exists():
            store.error(path, f"trace file {trace['path']} does not exist")
        index = store.dictionary_for(doc["context"].get("atoms_ref"))
        if index:
            for clause in doc["ltlf_clauses"]:
                for name in clause["ltlf"]["atoms"]:
                    atom = lookup_atom(index, name)
                    if atom is None:
                        store.error(path, f"atom '{name}' is not in the atom dictionary")
                    elif atom["status"] != "implemented":
                        store.warn(path, f"atom '{name}' is {atom['status']}: clause "
                                         f"'{clause['id']}' cannot be evaluated yet")

    elif schema == "human_decision" and doc.get("kind") == "restriction":
        formal = doc["formal"]
        index = store.dictionary_for(formal.get("atoms_ref"))
        if index:
            missing = set()
            for name in formal["clause"]["ltlf"]["atoms"]:
                atom = lookup_atom(index, name)
                if atom is None or atom["status"] != "implemented":
                    missing.add(name)
            status = formal.get("grounding_status", {})
            declared = set(status.get("missing_atoms", []))
            if missing and status.get("state") != "missing_atoms":
                store.error(path, f"atoms not implemented {sorted(missing)} but grounding_status is not 'missing_atoms'")
            elif not missing and status.get("state") == "missing_atoms":
                store.error(path, "grounding_status says atoms are missing but every atom is implemented")
            elif missing != declared and status.get("state") == "missing_atoms":
                store.error(path, f"grounding_status.missing_atoms {sorted(declared)} should be {sorted(missing)}")

    elif schema == "template":
        slots = {s["name"] for s in doc["slots"]}
        text = doc["program_template"] + " " + " ".join(
            c["ltlf"]["formula"] + " " + " ".join(c["ltlf"]["atoms"]) for c in doc["ltlf_clauses"])
        used = set(re.findall(r"\{([a-z][a-z0-9_]*)\}", text))
        if used - slots:
            store.error(path, f"placeholders without a slot: {sorted(used - slots)}")
        if slots - used:
            store.error(path, f"slots never used: {sorted(slots - used)}")

    elif schema == "env_questions":
        ids = [q["id"] for q in doc["questions"]]
        if len(set(ids)) != len(ids):
            store.error(path, "duplicate question ids")

    elif schema == "env_envelope":
        bank = store.resolve(doc["question_bank_ref"]) if "question_bank_ref" in doc else None
        if bank:
            known = {q["id"] for q in bank[1].get("questions", [])}
            for a in doc.get("answers", []):
                if a["question_id"] not in known:
                    store.error(path, f"answer to unknown question '{a['question_id']}'")
            for s in doc.get("sections", []):
                for q in s["answers_questions"]:
                    if q not in known:
                        store.error(path, f"section '{s['name']}' refers to unknown question '{q}'")
        for obs in doc.get("observation_sets", []):
            if not (KNOWLEDGE_DIR / obs["file"]["path"]).exists():
                store.error(path, f"observation file {obs['file']['path']} does not exist")


def check_priors(store):
    classes = set()
    for schema, path, doc in store.single:
        if schema == "env_prior":
            classes |= {p["class"] for p in doc["priors"]}
    for schema, path, doc in store.single:
        if schema == "env_prior":
            for p in doc["priors"]:
                if p.get("parent") and p["parent"] not in classes:
                    store.error(path, f"prior '{p['id']}' has unknown parent class '{p['parent']}'")
                if not p["class"].startswith(p["domain"] + "."):
                    store.warn(path, f"prior '{p['id']}': class '{p['class']}' does not start with its domain '{p['domain']}'")


def check_trace(store, path, docs):
    if not docs:
        store.error(path, "empty trace")
        return
    header, end = docs[0], docs[-1]
    if header.get("type") != "header":
        store.error(path, "first line must be the header")
        return
    if end.get("type") != "end":
        store.error(path, "last line must be the end line")
    steps = [d for d in docs if d.get("type") == "step"]
    if any(d.get("type") not in ("header", "step", "end") for d in docs):
        store.error(path, "unknown line type")
    if [s.get("i") for s in steps] != list(range(len(steps))):
        store.error(path, "step indices must be 0, 1, 2, ... without gaps")
    if end.get("type") == "end" and end.get("steps") != len(steps):
        store.error(path, f"end line says {end.get('steps')} steps, file has {len(steps)}")
    if not steps:
        store.error(path, "a trace needs at least one step")
    times = [s.get("t_s", 0) for s in steps]
    if times != sorted(times):
        store.error(path, "t_s must not decrease")
    index = store.dictionary_for(header.get("atoms_ref"))
    if index:
        for s in steps:
            for name in s.get("atoms", {}):
                if lookup_atom(index, name) is None:
                    store.error(path, f"step {s.get('i')}: atom '{name}' is not in the atom dictionary")
                    break
    linked = {Path(d.get("execution", {}).get("trace", {}).get("path", "")).stem
              for schema, _p, d in store.single if schema == "record"}
    if header.get("record_id") and header["record_id"] not in store.by_id and header["record_id"] not in linked:
        store.warn(path, f"no record found for this trace ('{header['record_id']}'): "
                         f"review it with tools/approve.py")


def run_cross():
    store = load_store()
    check_ids_and_refs(store)
    for schema, path, doc in store.single:
        try:
            check_doc(store, schema, path, doc)
        except (KeyError, TypeError, AttributeError) as e:
            store.warn(path, f"cross-file checks skipped, document is malformed ({type(e).__name__}: {e})")
    check_priors(store)
    for schema, path, docs in store.lines:
        if schema == "trace":
            check_trace(store, path, docs)
    print(f"cross-file checks: {len(store.single) + len(store.lines)} files, "
          f"{len(store.errors)} error(s), {len(store.warnings)} warning(s)")
    for e in store.errors:
        print("  ERROR  " + e)
    for w in store.warnings:
        print("  warn   " + w)
    return len(store.errors)


# --------------------------------------------------------------------------------------
def main(argv):
    schemas = load_schemas()
    args = argv[1:]
    if args == ["--schemas"]:
        return 1 if check_schemas(schemas) else 0
    if args == ["--cross"]:
        return 1 if run_cross() else 0
    if args == ["--all"]:
        bad = check_schemas(schemas)
        groups = {}
        for schema, path in discover():
            groups.setdefault(schema, []).append(str(path))
        for schema, files in groups.items():
            bad += check_files(schemas, schema, files)
        bad += run_cross()
        print("ALL OK" if not bad else f"{bad} problem(s)")
        return 1 if bad else 0
    if len(args) >= 2 and not args[0].startswith("--"):
        return 1 if check_files(schemas, args[0], args[1:]) else 0
    print(__doc__)
    return 2


if __name__ == "__main__":
    sys.exit(main(sys.argv))
