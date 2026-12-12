#!/usr/bin/env python3
"""Evaluate ltlf-v1 formulas (knowledge/docs/ltlf-syntax.md) over a finite trace.

    python knowledge/tools/ltlf_eval.py --selftest
    python knowledge/tools/ltlf_eval.py --formula "F holding_remotecontrol" --trace knowledge/examples/trace_pick_remote.jsonl

Parser precedence, tightest first:  ! X WX F G   >   U R (right-assoc)   >   &   >   |   >   -> <-> (right-assoc).
Always parenthesise anyway.

A formula is evaluated at position 0 of the trace's 'step' lines. If a formula uses an atom that the trace
did not record, the verdict is 'undetermined' (not 'violated'): the trace simply cannot tell.
"""
import argparse
import json
import re
import sys
from pathlib import Path

TOKEN = re.compile(r"\s*(<->|->|[()!&|]|[A-Za-z][A-Za-z0-9_]*)")


class LtlfError(ValueError):
    pass


def tokenize(text):
    text, pos, out = text.strip(), 0, []
    while pos < len(text):
        m = TOKEN.match(text, pos)
        if not m:
            raise LtlfError(f"unexpected character near {text[pos:pos + 12]!r}")
        out.append(m.group(1))
        pos = m.end()
    return out


class _Parser:
    def __init__(self, tokens):
        self.t, self.i = tokens, 0

    def peek(self):
        return self.t[self.i] if self.i < len(self.t) else None

    def take(self, expected=None):
        tok = self.peek()
        if tok is None or (expected is not None and tok != expected):
            raise LtlfError(f"expected {expected or 'more input'} but found {tok!r}")
        self.i += 1
        return tok

    def parse(self):
        node = self.expr()
        if self.peek() is not None:
            raise LtlfError(f"unexpected {self.peek()!r}")
        return node

    def expr(self):
        left = self.or_()
        if self.peek() in ("->", "<->"):
            op = self.take()
            return ("imp" if op == "->" else "iff", left, self.expr())
        return left

    def or_(self):
        node = self.and_()
        while self.peek() == "|":
            self.take()
            node = ("or", node, self.and_())
        return node

    def and_(self):
        node = self.until()
        while self.peek() == "&":
            self.take()
            node = ("and", node, self.until())
        return node

    def until(self):
        left = self.unary()
        if self.peek() in ("U", "R"):
            op = self.take()
            return (op, left, self.until())
        return left

    def unary(self):
        tok = self.peek()
        if tok == "!":
            self.take()
            return ("not", self.unary())
        if tok in ("X", "WX", "F", "G"):
            self.take()
            return (tok, self.unary())
        return self.primary()

    def primary(self):
        tok = self.take()
        if tok == "(":
            node = self.expr()
            self.take(")")
            return node
        if tok in ("true", "false", "last"):
            return (tok,)
        if re.fullmatch(r"[a-z][a-z0-9_]*", tok):
            return ("atom", tok)
        raise LtlfError(f"unexpected {tok!r}")


def parse(formula):
    return _Parser(tokenize(formula)).parse()


def atoms_of(node):
    if node[0] == "atom":
        return {node[1]}
    out = set()
    for child in node[1:]:
        if isinstance(child, tuple):
            out |= atoms_of(child)
    return out


def _vec(node, states):
    """Truth value of node at every position of the trace."""
    n, op = len(states), node[0]
    if op == "atom":
        return [bool(s[node[1]]) for s in states]
    if op == "true":
        return [True] * n
    if op == "false":
        return [False] * n
    if op == "last":
        return [i == n - 1 for i in range(n)]
    if op == "not":
        return [not x for x in _vec(node[1], states)]
    if op in ("and", "or", "imp", "iff"):
        a, b = _vec(node[1], states), _vec(node[2], states)
        f = {"and": lambda x, y: x and y, "or": lambda x, y: x or y,
             "imp": lambda x, y: (not x) or y, "iff": lambda x, y: x == y}[op]
        return [f(x, y) for x, y in zip(a, b)]
    if op == "X":
        a = _vec(node[1], states)
        return [i < n - 1 and a[i + 1] for i in range(n)]
    if op == "WX":
        a = _vec(node[1], states)
        return [i == n - 1 or a[i + 1] for i in range(n)]
    if op in ("F", "G"):
        a, v = _vec(node[1], states), [False] * n
        for i in reversed(range(n)):
            last = i == n - 1
            v[i] = (a[i] or (not last and v[i + 1])) if op == "F" else (a[i] and (last or v[i + 1]))
        return v
    if op in ("U", "R"):
        a, b, v = _vec(node[1], states), _vec(node[2], states), [False] * n
        for i in reversed(range(n)):
            last = i == n - 1
            if op == "U":
                v[i] = b[i] or (a[i] and not last and v[i + 1])
            else:
                v[i] = b[i] and (a[i] or last or v[i + 1])
        return v
    raise LtlfError(f"unknown operator {op!r}")


def check(formula, states):
    """states: list of {atom: bool}. -> {'verdict': satisfied|violated|undetermined, ...}"""
    ast = parse(formula)
    if not states:
        return {"verdict": "undetermined", "reason": "the trace has no steps"}
    missing = sorted(a for a in atoms_of(ast) if any(a not in s for s in states))
    if missing:
        return {"verdict": "undetermined", "reason": f"atoms not recorded in the trace: {missing}"}
    vec = _vec(ast, states)
    out = {"verdict": "satisfied" if vec[0] else "violated"}
    if not vec[0] and ast[0] == "G":
        inner = _vec(ast[1], states)
        out["first_violation_step"] = next(i for i, ok in enumerate(inner) if not ok)
    return out


def read_trace(path):
    """-> (header, steps, end) from a trace .jsonl file."""
    lines = [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines() if line.strip()]
    steps = [x for x in lines if x.get("type") == "step"]
    return (lines[0] if lines else {}), steps, (lines[-1] if lines else {})


# --------------------------------------------------------------------------------------
def selftest():
    names = ["a", "b", "c", "p", "q"]

    def trace(*true_sets):
        return [{n: n in s for n in names} for s in true_sets]

    cases = [
        ("F p", trace(set(), set(), {"p"}), True),
        ("F p", trace(set()), False),
        ("G p", trace({"p"}, {"p"}), True),
        ("G p", trace({"p"}, set()), False),
        ("X p", trace({"p"}), False),
        ("WX p", trace({"p"}), True),
        ("X p", trace(set(), {"p"}), True),
        ("p U q", trace({"p"}, {"p"}, {"q"}), True),
        ("p U q", trace({"p"}, set()), False),
        ("last", trace(set()), True),
        ("last", trace(set(), set()), False),
        ("F last", trace(set(), set()), True),
        ("G (a -> !b)", trace({"a"}, {"b"}, {"a"}), True),
        ("G (a -> !b)", trace({"a", "b"}), False),
        ("F (p & F q)", trace({"p"}, set(), {"q"}), True),
        ("F (p & F q)", trace({"q"}, {"p"}), False),
        ("p R q", trace({"q"}, {"q"}), True),
        ("p R q", trace({"q"}, set()), False),
        ("p R q", trace({"p", "q"}, set()), True),
        ("a | b & c", trace({"a"}), True),
        ("a | b & c", trace({"b"}), False),
        ("!F p", trace(set()), True),
        ("a -> b -> c", trace({"a"}), True),
        ("a <-> b", trace({"a"}), False),
        ("F (last & p)", trace(set(), {"p"}), True),
    ]
    bad = 0
    for formula, states, expected in cases:
        got = check(formula, states)["verdict"] == "satisfied"
        if got != expected:
            bad += 1
            print(f"FAIL  {formula!r} over {[sorted(k for k, v in s.items() if v) for s in states]}: "
                  f"expected {expected}, got {got}")
    r = check("G (a -> !b)", trace({"a"}, {"b"}, {"a", "b"}))
    if r != {"verdict": "violated", "first_violation_step": 2}:
        bad += 1
        print("FAIL  first_violation_step:", r)
    if check("F zzz", trace(set()))["verdict"] != "undetermined":
        bad += 1
        print("FAIL  missing atom should be undetermined")
    for text in ("F", "(a", "a &", "a b", "Fa"):
        try:
            parse(text)
            bad += 1
            print(f"FAIL  {text!r} should not parse")
        except LtlfError:
            pass
    total = len(cases) + 7      # + first_violation_step, missing atom, 5 syntax errors
    print(f"{total - bad}/{total} checks passed" if bad else f"all {total} checks passed")
    return 1 if bad else 0


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--formula")
    ap.add_argument("--trace")
    args = ap.parse_args()
    if args.selftest:
        return selftest()
    if not (args.formula and args.trace):
        ap.print_help()
        return 2
    _, steps, _ = read_trace(args.trace)
    print(json.dumps(check(args.formula, [s["atoms"] for s in steps]), indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
