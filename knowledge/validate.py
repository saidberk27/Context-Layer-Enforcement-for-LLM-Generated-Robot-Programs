#!/usr/bin/env python3
"""Validate knowledge-layer documents against their JSON Schemas.

Usage:
    python knowledge/validate.py --schemas
        check that every schema in knowledge/schema/ is itself a valid JSON Schema
    python knowledge/validate.py <schema> <file> [<file> ...]
        <schema>: robot | record | atoms | trace | template | human_decision |
                  env_questions | env_prior | env_observation | env_answer | env_envelope
        *.jsonl = one document per line, anything else = one JSON document

Besides the schema it checks every LTLf object it finds: balanced parentheses, and the declared
'atoms' list equals the atoms used in 'formula'.

Needs: pip install "jsonschema>=4.18"
"""
import json
import re
import sys
from pathlib import Path

from jsonschema import Draft202012Validator
from referencing import Registry, Resource
from referencing.jsonschema import DRAFT202012

SCHEMA_DIR = Path(__file__).resolve().parent / "schema"
SUFFIX = ".schema.json"
ATOM_RE = re.compile(r"(?<![A-Za-z0-9_])[a-z](?:[a-z0-9_]|\{[a-z][a-z0-9_]*\})*")
RESERVED = {"last", "true", "false"}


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
            print(f"ok    {name}")
        except Exception as e:     # SchemaError
            bad += 1
            print(f"FAIL  {name}: {getattr(e, 'message', e)}")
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


def main(argv):
    schemas = load_schemas()
    if len(argv) == 2 and argv[1] == "--schemas":
        return 1 if check_schemas(schemas) else 0
    if len(argv) >= 3:
        return 1 if check_files(schemas, argv[1], argv[2:]) else 0
    print(__doc__)
    return 2


if __name__ == "__main__":
    sys.exit(main(sys.argv))
