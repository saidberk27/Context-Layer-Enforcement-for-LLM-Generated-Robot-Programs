#!/usr/bin/env python3
"""Build the robot ontology from the live code + knowledge/tools/robot_meta.py.

    python knowledge/tools/build_robot.py            write knowledge/robot/{robot.json, dsl.md, robot.ref.json}
    python knowledge/tools/build_robot.py --check    build in memory and compare with the files on disk

Run it INSIDE the environment the simulation runs in (the WSL venv): the software snapshot records the
Python, OS and package versions of whatever interpreter runs this script.

The build fails (nothing is written) when robot_meta.py and the code disagree: a command missing from
either side, a wrong parameter count, an unknown failure code, an example program the DSL rejects.

The content hash that robot_ref uses is the sha256 of the canonical JSON of robot.json without the
volatile fields 'created_at' and 'software.captured_at'.
"""
import argparse
import copy
import datetime
import hashlib
import importlib.metadata as importlib_metadata
import json
import os
import platform
import sys
from pathlib import Path

TOOLS_DIR = Path(__file__).resolve().parent
KNOWLEDGE_DIR = TOOLS_DIR.parent
ROOT = KNOWLEDGE_DIR.parent
ROBOT_DIR = KNOWLEDGE_DIR / "robot"
for _p in (str(ROOT), str(KNOWLEDGE_DIR), str(TOOLS_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import robot_dsl      # noqa: E402  (project root)
import robot_map      # noqa: E402
import sim_sensors    # noqa: E402
import robot_meta as meta   # noqa: E402

MODULES = {"robot_map": robot_map, "robot_dsl": robot_dsl, "sim_sensors": sim_sensors}
KIND_TITLES = [("action", "Actions"), ("sensor", "Sensors (read the robot's own sensors)"),
               ("query", "Queries (read memory and odometry)"), ("io", "Output"), ("math", "Math")]


# --------------------------------------------------------------------------------------
# hashing
# --------------------------------------------------------------------------------------
def canonical(obj):
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def sha256(data):
    if isinstance(data, str):
        data = data.encode("utf-8")
    return "sha256:" + hashlib.sha256(data).hexdigest()


def content_hash(doc):
    d = copy.deepcopy(doc)
    d.pop("created_at", None)
    (d.get("software") or {}).pop("captured_at", None)
    return sha256(canonical(d))


# --------------------------------------------------------------------------------------
# software snapshot
# --------------------------------------------------------------------------------------
def _os_pretty_name():
    try:
        with open("/etc/os-release", encoding="utf-8") as f:
            for line in f:
                if line.startswith("PRETTY_NAME="):
                    return line.split("=", 1)[1].strip().strip('"')
    except OSError:
        pass
    return None


def software_snapshot(now, warnings):
    release = platform.release()
    os_info = {"name": _os_pretty_name() or platform.system(), "release": release,
               "kernel": platform.version()}
    if "microsoft" in release.lower():
        wsl = {"version": "2" if "wsl2" in release.lower() else "1"}
        if os.environ.get("WSL_DISTRO_NAME"):
            wsl["distro"] = os.environ["WSL_DISTRO_NAME"]
        os_info["wsl"] = wsl
    else:
        warnings.append("not running inside WSL: the snapshot describes THIS interpreter, "
                        "not the simulation environment")

    if os.environ.get("CONDA_PREFIX"):
        venv = {"kind": "conda", "name": os.path.basename(os.environ["CONDA_PREFIX"])}
    elif sys.prefix != getattr(sys, "base_prefix", sys.prefix):
        venv = {"kind": "venv", "name": os.path.basename(sys.prefix)}
    else:
        venv = {"kind": "system"}

    packages = []
    for name, role in meta.WATCHED_PACKAGES:
        try:
            packages.append({"name": name, "version": importlib_metadata.version(name), "role": role})
        except importlib_metadata.PackageNotFoundError:
            pass

    sim = {"name": "ai2thor", "controller_settings": copy.deepcopy(meta.SIMULATOR_SETTINGS)}
    try:
        sim["version"] = importlib_metadata.version("ai2thor")
    except importlib_metadata.PackageNotFoundError:
        warnings.append("ai2thor is not installed in this interpreter: simulator version unknown")

    python = {"version": platform.python_version(), "implementation": platform.python_implementation()}
    fingerprint = sha256(canonical({"python": python, "os": [os_info["name"], release],
                                    "packages": packages}))
    return {"python": python, "os": os_info, "virtual_env": venv, "packages": packages,
            "simulator": sim, "captured_at": now, "fingerprint": fingerprint}


# --------------------------------------------------------------------------------------
# sections built from the code
# --------------------------------------------------------------------------------------
def build_body():
    rm, dsl, ss = robot_map, robot_dsl, sim_sensors
    return {
        "footprint_radius_m": rm.BODY_R,
        "camera": {"height_m": rm.CAM_HEIGHT, "fov_deg": rm.CAM_FOV,
                   "fov_axis": "vertical" if rm.CAM_FOV_VERTICAL else "horizontal",
                   "pitch_min_deg": dsl.PITCH_MIN, "pitch_max_deg": dsl.PITCH_MAX},
        "interaction_range_m": meta.INTERACTION_RANGE_M,
        "step_sizes": {"move_m": dsl.AI_MOVE_STEP, "turn_deg": dsl.AI_TURN_STEP},
        "stop_distance_m": dsl.STOP_DIST,
        "extra": {"navigation_pitch_deg": dsl.NAV_PITCH, "depth_range_m": rm.MAX_RANGE,
                  "detector_range_m": ss.MAX_DET_RANGE, "map_cell_m": rm.CELL,
                  "obstacle_height_band_m": [rm.OBST_MIN_H, rm.OBST_MAX_H],
                  "approach_reach_m": meta.APPROACH_REACH_M},
    }


def build_sensors():
    numbers = {"rgb_camera": {"fov_deg": robot_map.CAM_FOV},
               "depth_camera": {"range_m": robot_map.MAX_RANGE, "fov_deg": robot_map.CAM_FOV},
               "object_detector": {"range_m": sim_sensors.MAX_DET_RANGE, "fov_deg": robot_map.CAM_FOV}}
    out = []
    for sid, text in meta.SENSOR_TEXT.items():
        s = {"id": sid}
        s.update(copy.deepcopy(text))
        s.update(numbers.get(sid, {}))
        out.append(s)
    return out


def build_constants(errors):
    out = []
    for module, symbol, unit, meaning in meta.CONSTANTS:
        mod = MODULES.get(module)
        if mod is None or not hasattr(mod, symbol):
            errors.append(f"constant {module}.{symbol} does not exist")
            continue
        value = getattr(mod, symbol)
        if not isinstance(value, (bool, int, float, str)):
            errors.append(f"constant {module}.{symbol} is not a plain number / string / bool")
            continue
        c = {"name": symbol, "value": value, "meaning": meaning, "source_symbol": f"{module}.{symbol}"}
        if unit:
            c["unit"] = unit
        out.append(c)
    for name, value, unit, meaning, source in meta.INLINE_CONSTANTS:
        c = {"name": name, "value": value, "meaning": meaning, "source_symbol": source}
        if unit:
            c["unit"] = unit
        out.append(c)
    return out


def build_primitives(errors):
    prims, described = robot_dsl.PRIMS, meta.PRIMITIVES
    for name in prims:
        if name not in described:
            errors.append(f"command '{name}' is in robot_dsl.PRIMS but has no entry in robot_meta.PRIMITIVES")
    for name in described:
        if name not in prims:
            errors.append(f"robot_meta.PRIMITIVES describes '{name}', which is not in robot_dsl.PRIMS")
    out = []
    for name, (code_kind, lo, hi, _fn) in prims.items():
        m = described.get(name)
        if m is None:
            continue
        params = m["params"]
        if len(params) != hi:
            errors.append(f"'{name}': {len(params)} parameters described, PRIMS allows up to {hi}")
        if sum(1 for q in params if not q.get("optional")) != lo:
            errors.append(f"'{name}': PRIMS requires {lo} arguments, "
                          f"{sum(1 for q in params if not q.get('optional'))} described as required")
        seen_optional = False
        for q in params:
            if q.get("optional"):
                seen_optional = True
            elif seen_optional:
                errors.append(f"'{name}': required parameter '{q['name']}' after an optional one")
        if (code_kind == "pure") != (m["kind"] == "math"):
            errors.append(f"'{name}': kind '{m['kind']}' does not match PRIMS kind '{code_kind}'")
        for code in m.get("failure_modes", []):
            if code not in meta.ERRORS:
                errors.append(f"'{name}': unknown failure mode '{code}'")
        entry = {"name": name, "kind": m["kind"], "summary": m["summary"],
                 "params": copy.deepcopy(params), "returns": copy.deepcopy(m["returns"]),
                 "blocking": code_kind == "gen"}
        for key in ("preconditions", "effects", "failure_modes", "notes"):
            if m.get(key):
                entry[key] = copy.deepcopy(m[key])
        out.append(entry)
    return out


def build_error_taxonomy(primitives, errors):
    out = []
    for code, info in meta.ERRORS.items():
        raised = sorted(p["name"] for p in primitives if code in p.get("failure_modes", []))
        raised += info.get("raised_by_extra", [])
        if not raised:
            errors.append(f"failure mode '{code}' is not listed by any command")
        entry = {"code": code, "description": info["description"], "raised_by": raised,
                 "signal": info["signal"], "recoverable": info["recoverable"]}
        if info.get("recovery_hints"):
            entry["recovery_hints"] = list(info["recovery_hints"])
        out.append(entry)
    return out


def build_examples(errors):
    out = []
    for ex in meta.EXAMPLES:
        try:
            robot_dsl.compile_program(ex["program"])
        except robot_dsl.ProgramError as e:
            errors.append(f"example '{ex['command']}' is rejected by the DSL: {e}")
        out.append(copy.deepcopy(ex))
    return out


def build_document(now, errors, warnings):
    dsl = robot_dsl
    primitives = build_primitives(errors)
    limits = {"max_chars": dsl.MAX_CHARS, "max_lines": dsl.MAX_LINES, "max_depth": dsl.MAX_DEPTH,
              "max_loop": dsl.MAX_LOOP, "max_number": dsl.MAX_NUM, "max_string": dsl.MAX_STR,
              "statement_budget": dsl.STATEMENT_BUDGET, "call_depth": dsl.CALL_DEPTH,
              "max_wait_s": meta.MAX_WAIT_S}
    manipulation = copy.deepcopy(meta.MANIPULATION)
    manipulation["reach_m"] = meta.INTERACTION_RANGE_M
    return {
        "schema_version": meta.SCHEMA_VERSION,
        "id": meta.ONTOLOGY_ID,
        "version": meta.ONTOLOGY_VERSION,
        "created_at": now,
        "description": meta.DESCRIPTION,
        "software": software_snapshot(now, warnings),
        "body": build_body(),
        "sensors": build_sensors(),
        "locomotion": copy.deepcopy(meta.LOCOMOTION),
        "manipulation": manipulation,
        "dsl": {
            "version": meta.DSL_VERSION,
            "language": {"summary": meta.LANGUAGE["summary"], "subset_of": meta.LANGUAGE["subset_of"],
                         "allowed": list(meta.LANGUAGE["allowed"]),
                         "forbidden": list(meta.LANGUAGE["forbidden"]), "limits": limits},
            "coordinate_conventions": meta.COORDINATES,
            "primitives": primitives,
            "examples": build_examples(errors),
        },
        "skills": [],
        "error_taxonomy": build_error_taxonomy(primitives, errors),
        "constants": build_constants(errors),
    }


# --------------------------------------------------------------------------------------
# DSL reference (Markdown)
# --------------------------------------------------------------------------------------
def signature(prim):
    required = [q["name"] for q in prim["params"] if not q.get("optional")]
    optional = [q["name"] for q in prim["params"] if q.get("optional")]
    s = ", ".join(required)
    for name in optional:
        s += f"[{', ' if s else ''}{name}"
    s += "]" * len(optional)
    return f"{prim['name']}({s})"


def _ret(prim):
    r = prim["returns"]
    if r["type"] == "none":
        return "nothing"
    return r["type"] + (f" ({r['unit']})" if r.get("unit") else "")


def render_dsl_md(doc):
    dsl, lang = doc["dsl"], doc["dsl"]["language"]
    out = []
    add = out.append
    add("# Robot DSL reference")
    add("")
    add(f"DSL version {dsl['version']}, robot ontology `{doc['id']}` {doc['version']}. "
        "Generated by `knowledge/tools/build_robot.py` from the code and `robot_meta.py`; do not edit by hand.")
    add("")
    add("## Language")
    add("")
    add(lang["summary"])
    add("")
    add("**Allowed**")
    add("")
    out += [f"- {x}" for x in lang["allowed"]]
    add("")
    add("**Not available**")
    add("")
    out += [f"- {x}" for x in lang["forbidden"]]
    add("")
    add("**Limits**")
    add("")
    add("| Limit | Value |")
    add("|---|---|")
    out += [f"| {k} | {v:g} |" for k, v in lang["limits"].items()]
    add("")
    add("## Coordinates")
    add("")
    add(dsl["coordinate_conventions"])
    add("")
    add("Commands marked *blocking* take simulation time (they consume frames); the others return at once.")
    add("")
    for kind, title in KIND_TITLES:
        group = [p for p in dsl["primitives"] if p["kind"] == kind]
        if not group:
            continue
        add(f"## {title}")
        add("")
        for p in group:
            add(f"### `{signature(p)}` -> {_ret(p)}")
            add("")
            add(p["summary"])
            add("")
            if p["params"]:
                add("| Parameter | Type | Unit | Default | Description |")
                add("|---|---|---|---|---|")
                for q in p["params"]:
                    default = f"`{q['default']}`" if "default" in q else ("optional" if q.get("optional") else "")
                    add(f"| `{q['name']}` | {q['type']} | {q.get('unit', '')} | {default} | {q.get('description', '')} |")
                add("")
            if p["returns"].get("description"):
                add(f"- Returns: {p['returns']['description']}")
            add(f"- Blocking: {'yes' if p['blocking'] else 'no'}")
            for label, key in (("Preconditions", "preconditions"), ("Effects", "effects")):
                for item in p.get(key, []):
                    add(f"- {label[:-1] if label.endswith('s') else label}: {item}")
            if p.get("failure_modes"):
                add("- Failure modes: " + ", ".join(f"`{c}`" for c in p["failure_modes"]))
            if p.get("notes"):
                add(f"- Note: {p['notes']}")
            add("")
    add("## Failure modes")
    add("")
    add("| Code | Meaning | How it shows up | Recoverable | Raised by |")
    add("|---|---|---|---|---|")
    for e in doc["error_taxonomy"]:
        add(f"| `{e['code']}` | {e['description']} | {e['signal']} | {'yes' if e['recoverable'] else 'no'} "
            f"| {', '.join(e['raised_by'])} |")
    add("")
    add("## Examples")
    add("")
    for ex in dsl["examples"]:
        add(f"Command: *{ex['command']}*")
        add("")
        add("```python")
        add(ex["program"])
        add("```")
        if ex.get("note"):
            add("")
            add(ex["note"])
        add("")
    add("## Constants")
    add("")
    add("| Name | Value | Unit | Meaning |")
    add("|---|---|---|---|")
    for c in doc["constants"]:
        add(f"| `{c['name']}` | {c['value']} | {c.get('unit', '')} | {c['meaning']} |")
    add("")
    return "\n".join(out)


# --------------------------------------------------------------------------------------
# main
# --------------------------------------------------------------------------------------
def write_text(path, text):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        f.write(text)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--check", action="store_true", help="compare with the files on disk, write nothing")
    args = ap.parse_args()

    now = datetime.datetime.now(datetime.timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z")
    errors, warnings = [], []
    doc = build_document(now, errors, warnings)
    for w in warnings:
        print("warning:", w)
    if errors:
        print("BUILD FAILED: robot_meta.py and the code disagree:")
        for e in errors:
            print("  -", e)
        return 1

    md = render_dsl_md(doc)
    doc["dsl"]["documentation"] = {"path": "robot/dsl.md", "hash": sha256(md)}
    new_hash = content_hash(doc)
    ref = {"id": doc["id"], "version": doc["version"], "hash": new_hash}

    json_path, md_path, ref_path = ROBOT_DIR / "robot.json", ROBOT_DIR / "dsl.md", ROBOT_DIR / "robot.ref.json"
    old = None
    if json_path.exists():
        try:
            old = json.loads(json_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            old = None
    old_hash = content_hash(old) if old else None

    if args.check:
        if old_hash == new_hash:
            print(f"up to date: {doc['id']} {doc['version']} {new_hash}")
            return 0
        print("DRIFT: the code / robot_meta.py / environment no longer match knowledge/robot/robot.json")
        print(f"  on disk : {old_hash}")
        print(f"  rebuilt : {new_hash}")
        return 1

    if old_hash == new_hash:
        print(f"unchanged: {doc['id']} {doc['version']} {new_hash}")
        return 0
    if old and old.get("version") == doc["version"]:
        print("warning: content changed but ONTOLOGY_VERSION is still", doc["version"],
              "- bump it in robot_meta.py if records should treat this as a new robot version")

    write_text(md_path, md)
    write_text(json_path, json.dumps(doc, indent=2, ensure_ascii=False) + "\n")
    write_text(ref_path, json.dumps(ref, indent=2) + "\n")
    print(f"wrote {json_path}\nwrote {md_path}\nwrote {ref_path}")
    print("robot_ref:", json.dumps(ref))

    try:
        import validate
    except ImportError:
        print("note: jsonschema is not installed, so robot.json was not checked against the schema "
              '(pip install "jsonschema>=4.18")')
        return 0
    bad = validate.check_files(validate.load_schemas(), "robot", [str(json_path)])
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
