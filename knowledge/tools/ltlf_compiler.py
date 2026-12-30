#!/usr/bin/env python3
"""Compile a robot-DSL program into ltlf-v1 clauses (grammar: knowledge/docs/ltlf-syntax.md).

    python knowledge/tools/ltlf_compiler.py --selftest
    python knowledge/tools/ltlf_compiler.py --code 'if pick_up("Cup"):\\n    put_on("Table")'
    python knowledge/tools/ltlf_compiler.py --program-file prog.txt [--trace knowledge/runtime/traces/run-X.jsonl] [--json]
    python knowledge/tools/ltlf_compiler.py --run run-20261212T120000-123      # program from the run's .meta.json

The compiler is deterministic (no LLM). It symbolically executes the program once and describes what an
execution that follows the program must look like on the trace, using only atoms of the atom dictionary
(runtime/atoms/atoms.core.json). Rules (details: knowledge/docs/ltlf-compiler.md):

  * A command with an observable effect is an *achievement*:
        pick_up("X") -> holding_x     put_on("S") -> near_s & holding_nothing     drop() -> holding_nothing
        find("X") -> known_x          goto_object("X") -> near_x                  aim("X") -> see_x
        explore() -> explored_all
    An achievement that runs unconditionally becomes the goal clause  F <effect>.
  * Steps in sequence are chained:  F (a & F (b & F c))  (clause 'program_flow', role ordering).
  * if / while on an attempt (``if pick_up("X"):`` or ``ok = pick_up("X"); if ok:``):
        F ok -> F (ok & <rest of the success path>)   and   G !ok -> <failure path>
    if / while on a sensor that has an atom (see, known, holding, distance_to < 1.5, front < 0.45):
        F (c & <then path>) | F (!c & <else path>)
    if / while on anything else (the condition has no atom): a branch that is the only one with an
    effect is OPTIONAL and gets no clause (a note says so); when both branches have effects, one of the
    two paths must have happened.
  * Constant propagation: values of variables and function arguments are tracked, so
    ``target = "Cup"; pick_up(target)`` and ``def fetch(o): pick_up(o)`` are understood. Functions are inlined.
    ``for ... in range(n)`` with a known n is unrolled (at most UNROLL_MAX times). Statements after a
    conditional break / continue / return are optional.
  * Safety: a program that calls move_forward / move_backward / move_left / move_right gets
    ``G !collided`` (clause 'no_collision'). Switch off with default_safety=False / --no-safety.

Every clause is re-parsed with tools/ltlf_eval.py before it is returned; a clause that does not parse, is
longer than 1000 characters or changes its atoms when printed is dropped with a note.
Where the compiler weakens something (an optional branch, a loop checked fewer times, an unknown object) it says
so in `notes`; things that look like program bugs go to `warnings`.
"""
import argparse
import ast
import json
import operator
import re
import sys
from pathlib import Path

TOOLS_DIR = Path(__file__).resolve().parent
KNOWLEDGE_DIR = TOOLS_DIR.parent
ROOT = KNOWLEDGE_DIR.parent
for _p in (str(ROOT), str(TOOLS_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import ltlf_eval    # noqa: E402
import robot_dsl    # noqa: E402

COMPILER_VERSION = "0.1.0"
ATOMS_PATH = KNOWLEDGE_DIR / "runtime" / "atoms" / "atoms.core.json"
TRACE_DIR = KNOWLEDGE_DIR / "runtime" / "traces"
NEAR_M = 1.5               # must equal the threshold of near_{obj} in atoms.core.json
UNROLL_MAX = 2             # a loop with a known count is checked as at most this many repetitions
CALL_DEPTH = 6             # nested user functions that are inlined
MAX_FORMULA = 1000         # schema limit (common.schema.json ltlf.formula)
MOVES = ("move_forward", "move_backward", "move_left", "move_right")
UNKNOWN = object()         # "value not known statically"


# --------------------------------------------------------------------------------------
# formula AST: the same tuples tools/ltlf_eval.py parses into
# --------------------------------------------------------------------------------------
TRUE, FALSE = ("true",), ("false",)


def atom_node(name):
    return ("atom", name)


def NOT(x):
    if x == TRUE:
        return FALSE
    if x == FALSE:
        return TRUE
    if x[0] == "not":
        return x[1]
    return ("not", x)


def AND(*xs):
    """Conjunction; None and true are skipped (None means 'no requirement')."""
    out = None
    for x in xs:
        if x is None or x == TRUE:
            continue
        if x == FALSE:
            return FALSE
        out = x if out is None else ("and", out, x)
    return TRUE if out is None else out


def OR(*xs):
    """Disjunction; None means 'no requirement' = true."""
    out = None
    for x in xs:
        if x is None or x == TRUE:
            return TRUE
        if x == FALSE:
            continue
        out = x if out is None else ("or", out, x)
    return FALSE if out is None else out


def IMP(a, b):
    if b is None or b == TRUE or a == FALSE:
        return TRUE
    if a == TRUE:
        return b
    return ("imp", a, b)


def F(x):
    return x if x in (TRUE, FALSE) else ("F", x)


def G(x):
    return x if x in (TRUE, FALSE) else ("G", x)


def req(f):
    """true -> None (no requirement)."""
    return None if f == TRUE else f


_BIN = {"and": "&", "or": "|", "imp": "->", "iff": "<->"}


def to_text(node, top=True):
    """Formula AST -> ltlf-v1 text. Binary sub-formulas are always parenthesised."""
    op = node[0]
    if op == "atom":
        return node[1]
    if op in ("true", "false", "last"):
        return op
    if op == "not":
        return "!" + to_text(node[1], False)
    if op in ("F", "G", "X", "WX"):
        return f"{op} " + to_text(node[1], False)
    if op in ("and", "or"):
        parts = []

        def flat(n):
            if n[0] == op:
                flat(n[1])
                flat(n[2])
            else:
                parts.append(to_text(n, False))

        flat(node)
        s = f" {_BIN[op]} ".join(parts)
    elif op in ("imp", "iff"):
        s = f"{to_text(node[1], False)} {_BIN[op]} {to_text(node[2], False)}"
    else:
        raise ValueError(f"cannot print operator {op!r}")
    return s if top else f"({s})"


def _has_temporal(n):
    if n[0] in ("F", "G", "X", "WX"):
        return True
    return any(isinstance(c, tuple) and _has_temporal(c) for c in n[1:])


def _has_op(n, ops):
    if n[0] in ops:
        return True
    return any(isinstance(c, tuple) and _has_op(c, ops) for c in n[1:])


# --------------------------------------------------------------------------------------
# atom dictionary
# --------------------------------------------------------------------------------------
class AtomIndex:
    """Same lookup rule as validate.atom_index / lookup_atom, without importing jsonschema."""

    def __init__(self, atoms_doc):
        self.exact, self.templates = {}, []
        for atom in atoms_doc.get("atoms", []):
            name = atom["name"]
            if "{" in name:
                pattern = re.sub(r"\\\{[a-z][a-z0-9_]*\\\}", "[a-z0-9_]+", re.escape(name))
                self.templates.append((re.compile("^" + pattern + "$"), atom))
            else:
                self.exact[name] = atom

    def lookup(self, name):
        if name in self.exact:
            return self.exact[name]
        for rx, atom in self.templates:
            if rx.match(name):
                return atom
        return None


def load_atoms():
    return json.loads(ATOMS_PATH.read_text(encoding="utf-8"))


# --------------------------------------------------------------------------------------
# intermediate representation
# --------------------------------------------------------------------------------------
class AttemptRef:
    """Value of a variable that holds the result of an attempt (ok = pick_up("X"))."""

    def __init__(self, ach):
        self.ach = ach


class Ach:
    """An achievement: a command whose effect is visible in atoms."""

    def __init__(self, goal, line, prim, post_held, label):
        self.goal = goal              # formula AST of the effect
        self.line = line
        self.prim = prim
        self.post_held = post_held    # None = gripper unchanged, "" = empty, "name" = holds name
        self.label = label            # snake_case text for clause ids
        self.consumed = False         # its result is tested by an if / while: the Branch covers it
        self.placed = False           # already in the plan (statement or assignment)


class Branch:
    """kind: 'attempt' (then = success path, els = failure path), 'state' (cond = formula AST) or
    'opaque' (text = the condition, which has no atom)."""

    def __init__(self, kind, line, then, els, cond=None, ach=None, text=""):
        self.kind, self.line, self.then, self.els = kind, line, then, els
        self.cond, self.ach, self.text = cond, ach, text


class Ctx:
    """Symbolic state: constants known for variables, and what the gripper holds."""

    def __init__(self, env=None, held=UNKNOWN):
        self.env = dict(env or {})
        self.held = held          # "" = empty, "name" = holds name, UNKNOWN

    def fork(self):
        return Ctx(self.env, self.held)


def _same(a, b):
    return a is b or (isinstance(a, (bool, int, float, str)) and type(a) is type(b) and a == b)


def merge(ctxs):
    """-> (env, held) valid on every path; whatever differs becomes UNKNOWN."""
    keys = set()
    for c in ctxs:
        keys |= set(c.env)
    env = {}
    for k in keys:
        vals = [c.env.get(k, UNKNOWN) for c in ctxs]
        env[k] = vals[0] if all(_same(vals[0], v) for v in vals[1:]) else UNKNOWN
    held = ctxs[0].held if all(_same(ctxs[0].held, c.held) for c in ctxs[1:]) else UNKNOWN
    return env, held


def _has_return(stmt):
    return any(isinstance(n, ast.Return) for n in ast.walk(stmt))


def _has_break(stmts):
    """A break that ends the loop whose body is stmts (inner loops are not searched)."""
    for s in stmts:
        if isinstance(s, ast.Break):
            return True
        if isinstance(s, ast.If) and (_has_break(s.body) or _has_break(s.orelse)):
            return True
    return False


def _escapes(s):
    """True if executing s may leave the enclosing block early (break / continue / return)."""
    if isinstance(s, (ast.Break, ast.Continue, ast.Return)):
        return True
    if isinstance(s, ast.If):
        return any(_escapes(x) for x in s.body + s.orelse)
    if isinstance(s, (ast.For, ast.While)):
        return any(_has_return(x) for x in s.body)
    return False


_ARITH = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul,
          ast.Div: operator.truediv, ast.FloorDiv: operator.floordiv, ast.Mod: operator.mod}
_COMPARE = {ast.Eq: operator.eq, ast.NotEq: operator.ne, ast.Lt: operator.lt, ast.LtE: operator.le,
            ast.Gt: operator.gt, ast.GtE: operator.ge}
_PLAIN = (bool, int, float, str)


def _is_number(v):
    return isinstance(v, (int, float)) and not isinstance(v, bool)


def norm_obj(text):
    """Object class name -> the form used inside atom names (same rule as trace_recorder.program_objects)."""
    return re.sub(r"[^a-z0-9]", "", text.lower())


# --------------------------------------------------------------------------------------
# the compiler
# --------------------------------------------------------------------------------------
class Compiler:
    def __init__(self, tree, atoms_doc, default_safety=True):
        self.tree = tree
        self.index = AtomIndex(atoms_doc)
        self.default_safety = default_safety
        self.notes, self.warnings = [], []
        self.atoms_used = {}                   # atom name -> status in the dictionary
        self.display, self.objects = {}, set()  # normalised object name -> name as written, and the set of them
        self.defs = {s.name: s for s in tree.body if isinstance(s, ast.FunctionDef)}
        self.stack = []
        self.has_move = any(isinstance(n, ast.Call) and isinstance(n.func, ast.Name) and n.func.id in MOVES
                            for n in ast.walk(tree))

    # -- messages
    def note(self, line, msg):
        text = f"line {line}: {msg}" if line else msg
        if text not in self.notes:
            self.notes.append(text)

    def warn(self, line, msg):
        text = f"line {line}: {msg}" if line else msg
        if text not in self.warnings:
            self.warnings.append(text)

    # -- atoms and objects
    def atom(self, name):
        info = self.index.lookup(name)
        if info is None:
            self.note(None, f"atom '{name}' is not in the atom dictionary; whatever needed it is not checked")
            return None
        self.atoms_used[name] = info["status"]
        return atom_node(name)

    def obj(self, node, ctx, line, prim):
        """Argument node -> normalised object name, or None when it is not known statically."""
        v = self.fold(node, ctx.env)
        if isinstance(v, str):
            n = norm_obj(v)
            if n and n[0].isalpha():
                self.display.setdefault(n, v)
                self.objects.add(n)
                return n
        self.note(line, f"{prim}(...): the object is not a known constant, so no clause is made for it")
        return None

    # -- constant folding
    def fold(self, node, env):
        if isinstance(node, ast.Constant):
            return node.value if isinstance(node.value, _PLAIN) else UNKNOWN
        if isinstance(node, ast.Name):
            v = env.get(node.id, UNKNOWN)
            return v if isinstance(v, _PLAIN) else UNKNOWN
        if isinstance(node, ast.UnaryOp):
            v = self.fold(node.operand, env)
            if v is UNKNOWN:
                return UNKNOWN
            if isinstance(node.op, ast.Not):
                return not v
            if not _is_number(v):
                return UNKNOWN
            return -v if isinstance(node.op, ast.USub) else v
        if isinstance(node, ast.BinOp):
            a, b = self.fold(node.left, env), self.fold(node.right, env)
            op = _ARITH.get(type(node.op))
            if op is None or not (_is_number(a) and _is_number(b)):
                return UNKNOWN
            try:
                return op(float(a), float(b))
            except (ZeroDivisionError, OverflowError, ValueError):
                return UNKNOWN
        if isinstance(node, ast.Compare):
            left = self.fold(node.left, env)
            if left is UNKNOWN:
                return UNKNOWN
            for op, comp in zip(node.ops, node.comparators):
                right = self.fold(comp, env)
                fn = _COMPARE.get(type(op))
                if right is UNKNOWN or fn is None:
                    return UNKNOWN
                try:
                    if not fn(left, right):
                        return False
                except TypeError:
                    return UNKNOWN
                left = right
            return True
        if isinstance(node, ast.BoolOp):
            is_and = isinstance(node.op, ast.And)
            v = UNKNOWN
            for x in node.values:
                v = self.fold(x, env)
                if v is UNKNOWN:
                    return UNKNOWN
                if (not v) if is_and else v:
                    return v
            return v
        return UNKNOWN

    # -- achievements
    def make_ach(self, prim, node, ctx):
        """Primitive call -> Ach, or None when the command has no effect an atom can express."""
        line, args = node.lineno, node.args

        def first():
            return self.obj(args[0], ctx, line, prim) if args else None

        if prim == "pick_up":
            o = first()
            a = self.atom(f"holding_{o}") if o else None
            if a is None:
                return None
            if ctx.held not in ("", UNKNOWN):
                self.warn(line, f"pick_up('{o}') while the gripper already holds '{ctx.held}'; it would fail")
            return Ach(a, line, prim, o, f"pick_up_{o}")
        if prim == "put_on":
            s = first()
            near = self.atom(f"near_{s}") if s else None
            empty = self.atom("holding_nothing")
            if near is None or empty is None:
                return None
            if ctx.held == "":
                self.warn(line, f"put_on('{s}') with an empty gripper (nothing was picked up before); it would fail")
            return Ach(AND(near, empty), line, prim, "", f"put_on_{s}")
        if prim == "drop":
            a = self.atom("holding_nothing")
            return Ach(a, line, prim, "", "drop") if a is not None else None
        if prim in ("find", "goto_object", "aim"):
            o = first()
            kind = {"find": "known", "goto_object": "near", "aim": "see"}[prim]
            a = self.atom(f"{kind}_{o}") if o else None
            return Ach(a, line, prim, None, f"{prim}_{o}") if a is not None else None
        if prim == "explore":
            a = self.atom("explored_all")
            return Ach(a, line, prim, None, "explore") if a is not None else None
        return None

    def place(self, ach, ctx, out):
        ach.placed = True
        out.append(ach)
        if ach.post_held is not None:
            ctx.held = ach.post_held

    # -- conditions
    def classify(self, node, ctx, allow_attempt=True):
        """-> ('const', bool) | ('state', formula) | ('attempt', Ach, negated) | ('opaque', text)"""
        v = self.fold(node, ctx.env)
        if v is not UNKNOWN:
            return ("const", bool(v))
        try:
            text = ast.unparse(node)
        except Exception:
            text = "?"
        opaque = ("opaque", text)
        if isinstance(node, ast.Name):
            ref = ctx.env.get(node.id)
            if allow_attempt and isinstance(ref, AttemptRef):
                return ("attempt", ref.ach, False)
            return opaque
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.Not):
            inner = self.classify(node.operand, ctx, allow_attempt)
            if inner[0] == "const":
                return ("const", not inner[1])
            if inner[0] == "state":
                return ("state", NOT(inner[1]))
            if inner[0] == "attempt":
                return ("attempt", inner[1], not inner[2])
            return opaque
        if isinstance(node, ast.BoolOp):
            parts = []
            for x in node.values:
                c = self.classify(x, ctx, False)
                if c[0] == "const":
                    parts.append(TRUE if c[1] else FALSE)
                elif c[0] == "state":
                    parts.append(c[1])
                else:
                    return opaque
            f = AND(*parts) if isinstance(node.op, ast.And) else OR(*parts)
            if f == TRUE:
                return ("const", True)
            if f == FALSE:
                return ("const", False)
            return ("state", f)
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
            name, args = node.func.id, node.args
            if name in self.defs:
                return opaque
            if name in ("see", "known") and len(args) == 1:
                o = self.obj(args[0], ctx, node.lineno, name)
                a = self.atom(f"{name}_{o}") if o else None
                return ("state", a) if a is not None else opaque
            if name == "holding" and not args:
                a = self.atom("holding_anything")
                return ("state", a) if a is not None else opaque
            if name in ("pick_up", "put_on", "drop", "find", "goto_object", "aim", "explore"):
                if not allow_attempt:
                    self.note(node.lineno, f"{name}(...) inside a compound condition: its effect is not modelled")
                    return opaque
                ach = self.make_ach(name, node, ctx)
                return ("attempt", ach, False) if ach is not None else opaque
            return opaque
        if isinstance(node, ast.Compare) and len(node.ops) == 1:
            return self.classify_compare(node, ctx, opaque)
        return opaque

    def classify_compare(self, node, ctx, opaque):
        op, left = node.ops[0], node.left
        right = self.fold(node.comparators[0], ctx.env)
        if not (isinstance(left, ast.Call) and isinstance(left.func, ast.Name)):
            return opaque
        name, args = left.func.id, left.args
        equality = isinstance(op, (ast.Eq, ast.NotEq))
        ordering = isinstance(op, (ast.Lt, ast.LtE, ast.Gt, ast.GtE))
        less = isinstance(op, (ast.Lt, ast.LtE))
        a = None
        negate = isinstance(op, ast.NotEq) or (ordering and not less)
        if name == "holding" and not args and equality and isinstance(right, str):
            if right == "":
                a = self.atom("holding_nothing")
            elif norm_obj(right) and norm_obj(right)[0].isalpha():
                self.display.setdefault(norm_obj(right), right)
                self.objects.add(norm_obj(right))
                a = self.atom(f"holding_{norm_obj(right)}")
        elif (name == "distance_to" and len(args) == 1 and ordering and _is_number(right) and right == NEAR_M):
            o = self.obj(args[0], ctx, node.lineno, name)
            a = self.atom(f"near_{o}") if o else None
        elif name == "front" and not args and ordering and _is_number(right) and right == robot_dsl.STOP_DIST:
            a = self.atom("blocked_ahead")
        if a is None:
            return opaque
        return ("state", NOT(a) if negate else a)

    # -- statements
    def call(self, node, ctx, out):
        """-> (value, achievement). The achievement is NOT in the plan yet: the caller places it."""
        name = node.func.id
        if name in self.defs:
            self.call_user(name, node, ctx, out)
            return UNKNOWN, None
        ach = self.make_ach(name, node, ctx)
        if name == "interact":
            ctx.held = UNKNOWN          # may pick up or put down
        return UNKNOWN, ach

    def call_user(self, name, node, ctx, out):
        if name in self.stack or len(self.stack) >= CALL_DEPTH:
            self.note(node.lineno, f"call of '{name}' is recursive or nested too deep and is not expanded")
            ctx.held = UNKNOWN
            return
        fn = self.defs[name]
        env = {p.arg: self.fold(a, ctx.env) for p, a in zip(fn.args.args, node.args)}
        child = Ctx(env, ctx.held)
        self.stack.append(name)
        try:
            self.walk_block(fn.body, child, out)
        finally:
            self.stack.pop()
        ctx.held = child.held

    @staticmethod
    def assigned(stmts):
        names = set()
        for s in stmts:
            for n in ast.walk(s):
                if isinstance(n, ast.Assign) and isinstance(n.targets[0], ast.Name):
                    names.add(n.targets[0].id)
                elif isinstance(n, ast.AugAssign) and isinstance(n.target, ast.Name):
                    names.add(n.target.id)
                elif isinstance(n, ast.For) and isinstance(n.target, ast.Name):
                    names.add(n.target.id)
        return names

    @staticmethod
    def forget(names, ctx):
        for n in names:
            ctx.env[n] = UNKNOWN

    @staticmethod
    def merge_into(ctx, ctxs):
        env, held = merge(ctxs)
        ctx.env, ctx.held = env, held

    def walk_block(self, stmts, ctx, out):
        for idx, s in enumerate(stmts):
            if isinstance(s, (ast.Break, ast.Continue, ast.Return)):
                return                      # the rest of this block is dead
            self.stmt(s, ctx, out)
            rest = stmts[idx + 1:]
            if rest and _escapes(s):
                tail_ctx, tail = ctx.fork(), []
                self.walk_block(rest, tail_ctx, tail)
                if self.has_req(tail):
                    self.note(rest[0].lineno, "the statements after a conditional break / continue / return "
                                              "are optional, so no clause requires them")
                out.append(Branch("opaque", rest[0].lineno, tail, [], text="the program did not leave the block early"))
                self.merge_into(ctx, [ctx, tail_ctx])
                return

    def stmt(self, s, ctx, out):
        if isinstance(s, ast.Expr):
            if isinstance(s.value, ast.Call):
                _, ach = self.call(s.value, ctx, out)
                if ach is not None:
                    self.place(ach, ctx, out)
        elif isinstance(s, ast.Assign):
            name = s.targets[0].id
            if isinstance(s.value, ast.Call):
                _, ach = self.call(s.value, ctx, out)
                if ach is not None:
                    self.place(ach, ctx, out)
                    ctx.env[name] = AttemptRef(ach)
                else:
                    ctx.env[name] = UNKNOWN
            else:
                ctx.env[name] = self.fold(s.value, ctx.env)
        elif isinstance(s, ast.AugAssign):
            cur, rhs = ctx.env.get(s.target.id, UNKNOWN), self.fold(s.value, ctx.env)
            op = _ARITH.get(type(s.op))
            value = UNKNOWN
            if op is not None and _is_number(cur) and _is_number(rhs):
                try:
                    value = op(float(cur), float(rhs))
                except (ZeroDivisionError, OverflowError, ValueError):
                    value = UNKNOWN
            ctx.env[s.target.id] = value
        elif isinstance(s, ast.If):
            self.stmt_if(s, ctx, out)
        elif isinstance(s, ast.While):
            self.stmt_while(s, ctx, out)
        elif isinstance(s, ast.For):
            self.stmt_for(s, ctx, out)
        # Pass, FunctionDef (already collected): nothing to do

    def stmt_if(self, s, ctx, out):
        cond = self.classify(s.test, ctx)
        kind = cond[0]
        if kind == "const":
            self.walk_block(s.body if cond[1] else s.orelse, ctx, out)
            return
        if kind == "attempt":
            _, ach, neg = cond
            ach.consumed = True
            good, bad = ctx.fork(), ctx.fork()
            if ach.post_held is not None:
                good.held = ach.post_held
            if ach.placed:
                bad.held = UNKNOWN          # the attempt is already behind us and may have changed the gripper
            good_ast, bad_ast = (s.orelse, s.body) if neg else (s.body, s.orelse)
            good_items, bad_items = [], []
            self.walk_block(good_ast, good, good_items)
            self.walk_block(bad_ast, bad, bad_items)
            out.append(Branch("attempt", s.lineno, good_items, bad_items, ach=ach))
            self.merge_into(ctx, [good, bad])
            return
        then_ctx, else_ctx = ctx.fork(), ctx.fork()
        then_items, else_items = [], []
        self.walk_block(s.body, then_ctx, then_items)
        self.walk_block(s.orelse, else_ctx, else_items)
        if kind == "state":
            out.append(Branch("state", s.lineno, then_items, else_items, cond=cond[1]))
        else:
            t_has, e_has = self.has_req(then_items), self.has_req(else_items)
            if t_has != e_has:
                self.note(s.lineno, f"the condition '{cond[1]}' has no atom, so the {'then' if t_has else 'else'} "
                                    "branch is optional and no clause requires it")
            out.append(Branch("opaque", s.lineno, then_items, else_items, text=cond[1]))
        self.merge_into(ctx, [then_ctx, else_ctx])

    def stmt_while(self, s, ctx, out):
        cond = self.classify(s.test, ctx, allow_attempt=False)
        kind = cond[0]
        if kind == "const" and not cond[1]:
            return
        self.forget(self.assigned(s.body), ctx)
        body_ctx, items = ctx.fork(), []
        self.walk_block(s.body, body_ctx, items)
        if kind == "const":                                     # while True: runs at least once
            out.extend(items)
            self.note(s.lineno, "the body of 'while True' is checked as if it ran once")
            ctx.env, ctx.held = body_ctx.env, body_ctx.held
            return
        if kind == "state":
            out.append(Branch("state", s.lineno, items, [], cond=cond[1]))
        else:
            if self.has_req(items):
                self.note(s.lineno, f"the loop condition '{cond[1]}' has no atom, so the loop body is optional "
                                    "and no clause requires it")
            out.append(Branch("opaque", s.lineno, items, [], text=cond[1]))
        self.merge_into(ctx, [ctx, body_ctx])                   # zero or more iterations

    def stmt_for(self, s, ctx, out):
        vals = [self.fold(a, ctx.env) for a in s.iter.args]
        n = None
        if all(_is_number(v) and v == int(v) for v in vals):
            try:
                n = len(range(*[int(v) for v in vals]))
            except (ValueError, OverflowError, TypeError):
                n = None
        self.forget(self.assigned(s.body) | {s.target.id}, ctx)
        if n == 0:
            return
        body_ctx, items = ctx.fork(), []
        if n is None:
            self.walk_block(s.body, body_ctx, items)
            if self.has_req(items):
                self.note(s.lineno, "the number of repetitions is not known, so the loop body is optional "
                                    "and no clause requires it")
            out.append(Branch("opaque", s.lineno, items, [], text="the loop runs at least once"))
            self.merge_into(ctx, [ctx, body_ctx])
            return
        stops_early = _has_break(s.body) or any(_has_return(x) for x in s.body)
        reps = 1 if stops_early else min(n, UNROLL_MAX)
        for _ in range(reps):
            self.walk_block(s.body, body_ctx, items)
        out.extend(items)
        if n > reps:
            self.note(s.lineno, f"a loop of {n} repetitions is checked as {reps}" +
                      (" (it can end early)" if stops_early else ""))
        ctx.env, ctx.held = body_ctx.env, body_ctx.held

    # -- plan -> formula
    def has_req(self, items):
        return self.trans(items, None) is not None

    def trans(self, items, k):
        """Formula that says 'these steps happen from here on, then k'. None = no requirement."""
        for item in reversed(items):
            k = self.trans1(item, k)
        return k

    def trans1(self, it, k):
        if isinstance(it, Ach):
            if it.consumed:
                return k
            return F(AND(it.goal, k))
        if it.kind == "attempt":
            g = it.ach.goal
            succ, fail = self.trans(it.then, k), self.trans(it.els, k)
            parts = []
            if succ is not None:
                parts.append(IMP(F(g), F(AND(g, succ))))
            if fail is not None:
                parts.append(IMP(G(NOT(g)), fail))
            return req(AND(*parts)) if parts else None
        p1, p2 = self.trans(it.then, k), self.trans(it.els, k)
        if p1 is None and p2 is None:
            return None
        if it.kind == "state":
            c = it.cond
            return OR(F(AND(c, p1)), F(AND(NOT(c), p2)))
        if self.has_req(it.then) and self.has_req(it.els):          # opaque: one of the two paths happened
            return OR(p1, p2)
        return k                                                    # opaque: optional

    # -- output
    def phrase(self, name):
        fixed = {"holding_nothing": "the gripper is empty",
                 "holding_anything": "the robot holds something",
                 "blocked_ahead": "an obstacle is right ahead",
                 "collided": "the robot has just bumped into something",
                 "explored_all": "the whole reachable area has been explored"}
        if name in fixed:
            return fixed[name]
        for prefix, text in (("holding_", "the robot holds the {}"), ("see_", "the robot sees the {}"),
                             ("known_", "the {} is in the robot's memory"), ("near_", "the robot is near the {}")):
            if name.startswith(prefix):
                rest = name[len(prefix):]
                return text.format(self.display.get(rest, rest))
        return name.replace("_", " ")

    def nl(self, n):
        op = n[0]
        if op == "atom":
            return self.phrase(n[1])
        if op == "not":
            return "it is not true that " + self.nl(n[1])
        if op == "F":
            return "at some point " + self.nl(n[1])
        if op == "G":
            return "at every point " + self.nl(n[1])
        if op == "and":
            if _has_temporal(n[2]) and not _has_temporal(n[1]):
                return f"{self.nl(n[1])}, and from then on {self.nl(n[2])}"
            return f"{self.nl(n[1])} and {self.nl(n[2])}"
        if op == "or":
            return f"either ({self.nl(n[1])}) or ({self.nl(n[2])})"
        if op == "imp":
            return f"if {self.nl(n[1])}, then {self.nl(n[2])}"
        return to_text(n)

    @staticmethod
    def check_formula(text, formula):
        if len(text) > MAX_FORMULA:
            return f"longer than {MAX_FORMULA} characters"
        try:
            parsed = ltlf_eval.parse(text)
        except ltlf_eval.LtlfError as e:
            return f"does not parse ({e})"
        if ltlf_eval.atoms_of(parsed) != ltlf_eval.atoms_of(formula):
            return "the atoms changed when the formula was printed"
        return ""

    def clause(self, cid, role, formula, text, line):
        sentence = self.nl(formula)
        sentence = sentence[0].upper() + sentence[1:] + "."
        if line:
            sentence += f" (program line {line})"
        return {"id": cid[:90], "role": role, "nl": sentence,
                "ltlf": {"syntax": "ltlf-v1", "formula": text, "atoms": sorted(ltlf_eval.atoms_of(formula))}}

    def build(self):
        items = []
        self.walk_block(self.tree.body, Ctx(), items)
        clauses, seen = [], set()

        def add(cid, role, formula, line=None):
            text = to_text(formula)
            if text in seen:
                return
            problem = self.check_formula(text, formula)
            if problem:
                self.note(None, f"clause '{cid}' was dropped: {problem}")
                return
            seen.add(text)
            clauses.append(self.clause(cid, role, formula, text, line))

        goal_no = 0
        for it in items:
            if isinstance(it, Ach) and not it.consumed:
                f = F(it.goal)
                if to_text(f) in seen:
                    continue
                goal_no += 1
                add(f"goal_{goal_no}_{it.label}", "goal", f, it.line)

        flow = self.trans(items, None)
        n_ach = sum(1 for it in items if isinstance(it, Ach) and not it.consumed)
        has_branch = any(isinstance(it, Branch) for it in items)
        if flow is not None and (has_branch or n_ach >= 2):
            conditional = _has_op(flow, ("imp", "or"))
            if len(to_text(flow)) <= MAX_FORMULA:
                add("conditional_flow" if conditional else "program_flow",
                    "postcondition" if conditional else "ordering", flow)
            else:
                self.note(None, "the formula for the whole program is longer than 1000 characters: it is split per "
                                "step and the order between the steps is not checked")
                k = 0
                for it in items:
                    if isinstance(it, Branch):
                        f = self.trans1(it, None)
                        if f is not None:
                            k += 1
                            add(f"branch_{k}_line_{it.line}", "postcondition", f, it.line)

        if self.default_safety and self.has_move:
            a = self.atom("collided")
            if a is not None:
                add("no_collision", "safety", G(NOT(a)))

        unenforceable = {}
        for c in clauses:
            bad = [a for a in c["ltlf"]["atoms"] if self.atoms_used.get(a, "implemented") != "implemented"]
            if bad:
                unenforceable[c["id"]] = bad
        return {"compiler": {"name": "ltlf_compiler", "version": COMPILER_VERSION},
                "clauses": clauses, "unenforceable": unenforceable,
                "notes": self.notes, "warnings": self.warnings,
                "objects": sorted(self.objects), "display": dict(sorted(self.display.items()))}


# --------------------------------------------------------------------------------------
# public API
# --------------------------------------------------------------------------------------
def compile_tree(tree, atoms_doc=None, default_safety=True):
    """Validated DSL AST (robot_dsl.compile_program) -> {clauses, unenforceable, notes, warnings, objects, ...}."""
    return Compiler(tree, atoms_doc if atoms_doc is not None else load_atoms(), default_safety).build()


def compile_text(text, atoms_doc=None, default_safety=True):
    """Program text -> same as compile_tree. Raises robot_dsl.ProgramError when the program is not valid."""
    return compile_tree(robot_dsl.compile_program(text), atoms_doc, default_safety)


# --------------------------------------------------------------------------------------
# command line
# --------------------------------------------------------------------------------------
def show(result, trace_states=None):
    for c in result["clauses"]:
        print(f"[{c['role']}] {c['id']}")
        print(f"    {c['ltlf']['formula']}")
        print(f"    {c['nl']}")
        if c["id"] in result["unenforceable"]:
            print(f"    cannot be checked on a trace yet: atoms {result['unenforceable'][c['id']]} are not implemented")
        if trace_states is not None:
            r = ltlf_eval.check(c["ltlf"]["formula"], trace_states)
            extra = f" (first violation at step {r['first_violation_step']})" if "first_violation_step" in r else ""
            print(f"    on the trace: {r['verdict']}{extra} {r.get('reason', '')}")
    if not result["clauses"]:
        print("no clauses: the program has no effect the atom dictionary can express")
    for n in result["notes"]:
        print("note   ", n)
    for w in result["warnings"]:
        print("warning", w)


def _states(names, *true_sets):
    return [{n: n in s for n in names} for s in true_sets]


def selftest():
    bad = 0
    total = 0

    def expect(label, code, formulas, roles=None):
        """formulas: {clause id: formula text} that compile_text must produce, exactly."""
        nonlocal bad, total
        total += 1
        try:
            got = {c["id"]: c["ltlf"]["formula"] for c in compile_text(code)["clauses"]}
            got_roles = {c["id"]: c["role"] for c in compile_text(code)["clauses"]}
        except Exception as e:      # ProgramError or a bug
            bad += 1
            print(f"FAIL  {label}: {type(e).__name__}: {e}")
            return
        if got != formulas or (roles and any(got_roles.get(k) != v for k, v in roles.items())):
            bad += 1
            print(f"FAIL  {label}\n      expected {formulas}\n      got      {got}")

    def verdict(label, code, clause_id, states, expected):
        nonlocal bad, total
        total += 1
        try:
            clauses = {c["id"]: c for c in compile_text(code)["clauses"]}
            got = ltlf_eval.check(clauses[clause_id]["ltlf"]["formula"], states)["verdict"]
        except Exception as e:
            bad += 1
            print(f"FAIL  {label}: {type(e).__name__}: {e}")
            return
        if got != expected:
            bad += 1
            print(f"FAIL  {label}: expected {expected}, got {got}")

    expect("single goal", 'pick_up("RemoteControl")',
           {"goal_1_pick_up_remotecontrol": "F holding_remotecontrol"})
    expect("pick then put", 'pick_up("RemoteControl")\nput_on("CoffeeTable")',
           {"goal_1_pick_up_remotecontrol": "F holding_remotecontrol",
            "goal_2_put_on_coffeetable": "F (near_coffeetable & holding_nothing)",
            "program_flow": "F (holding_remotecontrol & F (near_coffeetable & holding_nothing))"},
           {"program_flow": "ordering"})
    expect("success branch", 'if pick_up("RemoteControl"):\n    put_on("CoffeeTable")',
           {"conditional_flow": "F holding_remotecontrol -> "
                                "F (holding_remotecontrol & F (near_coffeetable & holding_nothing))"},
           {"conditional_flow": "postcondition"})
    expect("result kept in a variable", 'ok = pick_up("Cup")\nif ok:\n    put_on("Table")',
           {"conditional_flow": "F holding_cup -> F (holding_cup & F (near_table & holding_nothing))"})
    expect("sensor state", 'if see("Cup"):\n    pick_up("Cup")',
           {"conditional_flow": "F (see_cup & F holding_cup) | F !see_cup"})
    expect("only moves", "move_forward(1)\nturn_right(90)", {"no_collision": "G !collided"})
    expect("condition without an atom is optional", "while front() > 1:\n    move_forward(0.5)",
           {"no_collision": "G !collided"})
    expect("function and constant", 'def fetch(o):\n    pick_up(o)\nfetch("Cup")',
           {"goal_1_pick_up_cup": "F holding_cup"})
    expect("variable object", 'target = "Cup"\npick_up(target)', {"goal_1_pick_up_cup": "F holding_cup"})
    expect("unknown object", "n = front()\npick_up(n)", {})

    loop = 'for i in range(2):\n    pick_up("Cup")\n    put_on("Table")'
    names = ["holding_cup", "near_table", "holding_nothing"]
    verdict("loop done twice", loop, "program_flow",
            _states(names, {"holding_cup"}, {"near_table", "holding_nothing"}, {"holding_cup"},
                    {"near_table", "holding_nothing"}), "satisfied")
    verdict("loop done once", loop, "program_flow",
            _states(names, set(), {"holding_cup"}, {"near_table", "holding_nothing"}), "violated")
    branch = 'if pick_up("Cup"):\n    put_on("Table")'
    verdict("pick failed: nothing more is required", branch, "conditional_flow",
            _states(names, {"holding_nothing"}, {"holding_nothing"}), "satisfied")
    verdict("picked but never put", branch, "conditional_flow",
            _states(names, {"holding_nothing"}, {"holding_cup"}), "violated")
    verdict("picked and put", branch, "conditional_flow",
            _states(names, {"holding_nothing"}, {"holding_cup"}, {"near_table", "holding_nothing"}), "satisfied")

    total += 1
    try:
        compile_text("pick_up(")
        bad += 1
        print("FAIL  an invalid program should raise ProgramError")
    except robot_dsl.ProgramError:
        pass

    print(f"{total - bad}/{total} checks passed" if bad else f"all {total} checks passed")
    return 1 if bad else 0


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--selftest", action="store_true")
    src = ap.add_mutually_exclusive_group()
    src.add_argument("--code", help="program text (use \\n for line breaks)")
    src.add_argument("--program-file")
    src.add_argument("--run", help="run id: take the program from runtime/traces/<run>.meta.json")
    ap.add_argument("--trace", help="evaluate every clause on this trace (.jsonl)")
    ap.add_argument("--no-safety", action="store_true", help="do not add the default safety clauses")
    ap.add_argument("--json", action="store_true", help="print the whole result as JSON")
    args = ap.parse_args()
    if args.selftest:
        return selftest()
    if args.code:
        text = args.code.replace("\\n", "\n")
    elif args.program_file:
        text = Path(args.program_file).read_text(encoding="utf-8")
    elif args.run:
        text = json.loads((TRACE_DIR / f"{args.run}.meta.json").read_text(encoding="utf-8"))["program"]
    else:
        ap.print_help()
        return 2
    try:
        result = compile_text(text, default_safety=not args.no_safety)
    except robot_dsl.ProgramError as e:
        print("the program does not compile:", e)
        return 1
    if args.json:
        print(json.dumps(result, indent=2, ensure_ascii=False))
        return 0
    states = None
    if args.trace:
        _, steps, _ = ltlf_eval.read_trace(args.trace)
        states = [s["atoms"] for s in steps]
    show(result, states)
    return 0


if __name__ == "__main__":
    sys.exit(main())
