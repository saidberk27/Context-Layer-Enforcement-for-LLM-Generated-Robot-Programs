"""Records an execution trace (knowledge/schema/trace.schema.json) of every AI-mode program run.

Opt-in. walk_house.py calls install() only when the environment variable KNOWLEDGE_TRACE is set, so
without it nothing changes. The recorder does not touch robot_dsl.py or ai_control.py: install() swaps
ai_control.ProgramRunner for a subclass that reports what the program does.

What is recorded (one JSON line per trace step, file knowledge/runtime/traces/run-<time>.jsonl):
    header                     run id, atom dictionary and robot refs, local time of day
    step 'sense'               first line (initial state) and at most one per SENSE_MIN_INTERVAL_S
    step 'primitive_start'     a time-consuming command or sensor of the DSL starts
    step 'primitive_end'       it ends, with its return value
    step 'interrupt' / 'sense' last line: stopped by the user / finished or failed
    end                        number of steps and outcome
Every step carries the robot pose, the held object and the truth value of every atom of the atom
dictionary whose status is 'implemented'. Atoms with an {obj} parameter are instantiated for the object
names that appear as first argument of an object command in the program text (lower-cased).

Every program is also translated to LTLf by tools/ltlf_compiler.py when it starts: the clauses are printed and
stored under "ltlf" in the .meta.json sidecar (a failure of the compiler only prints one line).

Known simplification: for a nested call such as turn_right(most_open_direction()), the outer
'primitive_start' is written before its arguments are evaluated.

A failure inside the recorder switches it off for that run and prints one line; it never stops the
simulation or the program.
"""
import ast
import datetime
import json
import re
import time
from pathlib import Path

import robot_dsl
import robot_map

TOOLS_DIR = Path(__file__).resolve().parent
KNOWLEDGE_DIR = TOOLS_DIR.parent
ATOMS_PATH = KNOWLEDGE_DIR / "runtime" / "atoms" / "atoms.core.json"
REF_PATH = KNOWLEDGE_DIR / "robot" / "robot.ref.json"
TRACE_DIR = KNOWLEDGE_DIR / "runtime" / "traces"
SCHEMA_VERSION = "0.1.0"
SENSE_MIN_INTERVAL_S = 1.0
NEAR_M = 1.5          # must equal the threshold in atoms.core.json (near_{obj})
MOVES = ("move_forward", "move_backward", "move_left", "move_right")
OBJECT_PRIMS = {"pick_up", "put_on", "find", "goto_object", "aim", "see", "known", "obj_x", "obj_y",
                "distance_to", "bearing_to"}


# --------------------------------------------------------------------------------------
# atom evaluators: atom-dictionary name -> f(robot, ctx, obj) -> bool
# --------------------------------------------------------------------------------------
def _near(r, ctx, obj):
    hit = r.nearest_landmark(obj)
    return hit is not None and r.rel(hit[1]["x"], hit[1]["y"])[0] < NEAR_M


EVALUATORS = {
    "holding_nothing": lambda r, ctx, obj: not r.held,
    "holding_anything": lambda r, ctx, obj: bool(r.held),
    "holding_{obj}": lambda r, ctx, obj: bool(r.held) and robot_map.name_match(r.held, obj),
    "see_{obj}": lambda r, ctx, obj: r.visible_match(obj) is not None,
    "known_{obj}": lambda r, ctx, obj: r.nearest_landmark(obj) is not None,
    "near_{obj}": _near,
    "blocked_ahead": lambda r, ctx, obj: r.clearance(0.0, 10.0) < robot_dsl.STOP_DIST,
    "collided": lambda r, ctx, obj: (ctx.get("event") == "primitive_end" and ctx.get("primitive") in MOVES
                                     and ctx.get("result") is False),
}


def program_objects(tree):
    """Object class names (lower-case, a-z0-9) used as first argument of object commands."""
    out = []
    for node in ast.walk(tree):
        if (isinstance(node, ast.Call) and isinstance(node.func, ast.Name)
                and node.func.id in OBJECT_PRIMS and node.args):
            a = node.args[0]
            if isinstance(a, ast.Constant) and isinstance(a.value, str):
                name = re.sub(r"[^a-z0-9]", "", a.value.lower())
                if name and name[0].isalpha() and name not in out:
                    out.append(name)
    return out


def _iso_now():
    return datetime.datetime.now(datetime.timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z")


class TraceRecorder:
    def __init__(self, runner, atoms_doc):
        self.runner, self.robot, self.atoms_doc = runner, runner.robot, atoms_doc
        now = datetime.datetime.now(datetime.timezone.utc)
        self.run_id = now.strftime("run-%Y%m%dT%H%M%S") + f"-{now.microsecond // 1000:03d}"
        self.t0 = time.time()
        self.i = 0
        self.notes_seen = 0
        self.last_sense = 0.0
        self.closed = False
        self.f = None
        self.meta_fn = None          # outcome -> dict, written next to the trace as run-<time>.meta.json
        self.path = TRACE_DIR / f"{self.run_id}.jsonl"
        self.atoms = self._concrete_atoms(program_objects(runner.tree))

    def _concrete_atoms(self, objects):
        out, warned = [], False
        for atom in self.atoms_doc["atoms"]:
            if atom["status"] != "implemented":
                continue
            name = atom["name"]
            fn = EVALUATORS.get(name)
            if fn is None:
                if not warned:
                    print(f"trace recorder: no evaluator for implemented atom '{name}' (skipped)")
                    warned = True
                continue
            if "{obj}" in name:
                out += [(name.replace("{obj}", o), fn, o) for o in objects]
            elif "{" not in name:
                out.append((name, fn, None))
        return out

    def _write(self, obj):
        self.f.write(json.dumps(obj, ensure_ascii=False, separators=(",", ":")) + "\n")
        self.f.flush()

    def _fail(self, where, err):
        print(f"trace recorder: {where} failed ({type(err).__name__}: {err}); recording switched off")
        self.closed = True
        try:
            if self.f:
                self.f.close()
        except OSError:
            pass

    def start(self):
        try:
            TRACE_DIR.mkdir(parents=True, exist_ok=True)
            self.f = open(self.path, "w", encoding="utf-8", newline="\n")
            robot_ref = self.atoms_doc["robot_ref"]
            if REF_PATH.exists():
                robot_ref = json.loads(REF_PATH.read_text(encoding="utf-8"))
            self._write({"type": "header", "schema_version": SCHEMA_VERSION, "record_id": self.run_id,
                         "atoms_ref": {"id": self.atoms_doc["id"], "version": self.atoms_doc["version"]},
                         "robot_ref": robot_ref, "sampling": self.atoms_doc["sampling"]["mode"],
                         "started_at": _iso_now(), "time_of_day": datetime.datetime.now().strftime("%H:%M")})
            self._step("sense", None)
        except Exception as e:      # never break the simulation
            self._fail("start", e)

    def _step(self, event, primitive, result=None, extra_notes=()):
        r = self.robot
        ctx = {"event": event, "primitive": primitive, "result": result}
        step = {"type": "step", "i": self.i, "event": event, "t_s": round(time.time() - self.t0, 3),
                "wall_clock": _iso_now(), "line": int(self.runner.line or 0)}
        if primitive:
            step["primitive"] = primitive
        step["pose"] = {"x": round(r.x, 3), "y": round(r.y, 3), "heading_deg": round(r.th, 1),
                        "pitch_deg": round(r.pitch, 1)}
        step["held"] = r.held or ""
        step["atoms"] = {name: bool(fn(r, ctx, obj)) for name, fn, obj in self.atoms}
        if result is not None:
            step["result"] = result
        notes = list(self.runner.notes[self.notes_seen:]) + list(extra_notes)
        self.notes_seen = len(self.runner.notes)
        if notes:
            step["notes"] = notes
        self._write(step)
        self.i += 1
        self.last_sense = time.time()

    def event(self, event, primitive, result=None):
        if self.closed:
            return
        try:
            self._step(event, primitive, result)
        except Exception as e:
            self._fail("event", e)

    def sense(self, primitive):
        if self.closed or time.time() - self.last_sense < SENSE_MIN_INTERVAL_S:
            return
        self.event("sense", primitive)

    def finish(self, outcome, error=""):
        if self.closed:
            return
        try:
            if outcome == "interrupted":
                self._step("interrupt", None)
            else:
                self._step("sense", None, extra_notes=[f"error: {error}"] if error else ())
            self._write({"type": "end", "steps": self.i, "outcome": outcome, "finished_at": _iso_now()})
            self.f.close()
            self.closed = True
            if self.meta_fn:
                meta = self.meta_fn(outcome)
                self.path.with_suffix(".meta.json").write_text(
                    json.dumps(meta, indent=2, ensure_ascii=False) + "\n", encoding="utf-8", newline="\n")
            print(f"trace recorder: wrote {self.path}")
        except Exception as e:
            self._fail("finish", e)


class RecordingRunner(robot_dsl.ProgramRunner):
    atoms_doc = None      # set by install()
    panel = None          # the AIPanel, set by install(): source of prompt / generator info

    def __init__(self, text, robot):
        super().__init__(text, robot)         # may raise ProgramError: invalid programs leave no trace
        self._stack = []
        self._text = text
        self.rec = None
        try:
            self.rec = TraceRecorder(self, RecordingRunner.atoms_doc)
            self.rec.meta_fn = self._meta
            self.rec.start()
        except Exception as e:
            print(f"trace recorder: disabled ({type(e).__name__}: {e})")
            self.rec = None
        self.ltlf = self._compile_ltlf()

    def _compile_ltlf(self):
        """Every program that runs is translated to LTLf by tools/ltlf_compiler.py (deterministic, offline).
        The result is printed, and stored in the .meta.json sidecar as a record of what the compiler said
        at run time; tools/approve.py compiles again at review time, with the then-current atom dictionary."""
        try:
            import ltlf_compiler
            result = ltlf_compiler.compile_tree(self.tree, RecordingRunner.atoms_doc)
        except Exception as e:      # never break the simulation
            print(f"ltlf compiler: failed ({type(e).__name__}: {e})")
            return None
        for c in result["clauses"]:
            print(f"LTLf [{c['role']}] {c['id']}: {c['ltlf']['formula']}")
        for n in result["notes"] + result["warnings"]:
            print(f"LTLf note: {n}")
        return result

    def _meta(self, outcome):
        panel = RecordingRunner.panel
        meta = {"run_id": self.rec.run_id, "created_at": _iso_now(), "outcome": outcome,
                "prompt": getattr(panel, "_prompt", ""), "program": self._text,
                "source": getattr(panel, "source", ""), "gen_info": getattr(panel, "gen_info", ""),
                "notes": list(self.notes), "error": self.error}
        if self.ltlf:
            meta["ltlf"] = self.ltlf
        return meta

    def _call(self, n, env):
        name = n.func.id
        tracked = (name not in self.funcs and name in robot_dsl.PRIMS
                   and robot_dsl.PRIMS[name][0] == "gen")
        if tracked and self.rec:
            self._stack.append(name)
            self.rec.event("primitive_start", name)
        result = yield from super()._call(n, env)
        if tracked and self.rec:
            self._stack.pop()
            self.rec.event("primitive_end", name, result)
        return result

    def step(self, feedback=None):
        was_done = self.done
        intent = super().step(feedback)
        if self.rec:
            if self.done and not was_done:
                self.rec.finish("error" if self.error else "finished", self.error)
            elif intent.get("sense"):
                self.rec.sense(self._stack[-1] if self._stack else None)
        return intent

    def stop(self):
        super().stop()
        if self.rec:
            self.rec.finish("interrupted")


def install(ai=None):
    """Make AI mode record traces. Call once, before the first program runs."""
    import ai_control
    RecordingRunner.atoms_doc = json.loads(ATOMS_PATH.read_text(encoding="utf-8"))
    RecordingRunner.panel = ai
    ai_control.ProgramRunner = RecordingRunner
    print(f"trace recorder on: traces go to {TRACE_DIR}")
