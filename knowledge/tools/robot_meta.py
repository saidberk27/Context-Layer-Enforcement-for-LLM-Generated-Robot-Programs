"""Hand-maintained facts about the robot that the code does not state by itself.

build_robot.py combines this file with the live code (robot_dsl.PRIMS, constants in robot_map /
robot_dsl / sim_sensors) and refuses to build when the two disagree, e.g. a primitive that exists in
PRIMS but has no entry in PRIMITIVES. Everything here is English because it ends up in LLM-facing text.

Bump ONTOLOGY_VERSION / DSL_VERSION when the meaning of the robot or the DSL changes.
"""

SCHEMA_VERSION = "0.1.0"          # version of knowledge/schema/*.json the output conforms to
ONTOLOGY_ID = "robot.procthor-sim"
ONTOLOGY_VERSION = "0.1.0"
DSL_VERSION = "0.1.0"
DESCRIPTION = ("Single mobile base with one forward camera that can tilt, a depth sensor, an object "
               "detector and a one-object gripper. Knows only what it senses and maps itself.")

# Magic numbers that live inside function bodies in robot_dsl.py (not importable as constants).
INTERACTION_RANGE_M = 1.4         # p_pick_up: closest the robot must be to try a grab without a good aim
APPROACH_REACH_M = 1.35           # p_goto_object: camera-to-object distance it plans to stand at
MAX_WAIT_S = 30.0                 # p_wait: longest single wait

# Controller settings that are fixed in walk_house.py. Resolution, field of view and quality are
# command-line options there, so they belong in runtime records, not here.
SIMULATOR_SETTINGS = {"scene": "Procedural", "snapToGrid": False, "renderDepthImage": True}

# (distribution name, role) - recorded when installed
WATCHED_PACKAGES = [("ai2thor", "simulator"), ("procthor", "simulator"), ("numpy", "numeric"),
                    ("pygame", "ui"), ("Pillow", "io"), ("jsonschema", "other"), ("poml", "llm")]

# (module, symbol, unit, meaning) - value is read from the live module
CONSTANTS = [
    ("robot_map", "CELL", "m", "Occupancy-grid cell size."),
    ("robot_map", "GRID_N", "cells", "The map is GRID_N x GRID_N cells, start position in the middle."),
    ("robot_map", "PLAN_F", "cells", "A path-planning cell is PLAN_F x PLAN_F map cells."),
    ("robot_map", "MAX_RANGE", "m", "Depth readings beyond this range are ignored for mapping."),
    ("robot_map", "CAM_HEIGHT", "m", "Camera height above the floor."),
    ("robot_map", "CAM_FOV", "deg", "Default camera field of view (set_fov() can change it at runtime)."),
    ("robot_map", "CAM_FOV_VERTICAL", "", "True: the field of view is the vertical angle."),
    ("robot_map", "BODY_R", "m", "Radius of the robot body; cells under it are known to be free."),
    ("robot_map", "FLOOR_H", "m", "Depth points lower than this are floor, not obstacles."),
    ("robot_map", "OBST_MIN_H", "m", "Lowest height of a depth point that counts as an obstacle."),
    ("robot_map", "OBST_MAX_H", "m", "Highest height of a depth point that counts as an obstacle."),
    ("robot_map", "NEAR_BLIND", "m", "Unknown cells nearer than this are not treated as obstacles."),
    ("robot_map", "MERGE_DIST", "m", "Remembered objects of the same class closer than this are merged."),
    ("robot_dsl", "AI_MOVE_STEP", "m", "Distance covered per simulation frame while walking."),
    ("robot_dsl", "AI_TURN_STEP", "deg", "Angle turned per simulation frame."),
    ("robot_dsl", "NAV_PITCH", "deg", "Camera tilt used while navigating (so near floor and low obstacles are visible)."),
    ("robot_dsl", "PITCH_MIN", "deg", "Most upward camera tilt (negative = up)."),
    ("robot_dsl", "PITCH_MAX", "deg", "Most downward camera tilt."),
    ("robot_dsl", "STOP_DIST", "m", "move_until_blocked stops this far before an obstacle."),
    ("sim_sensors", "MAX_DET_RANGE", "m", "Object detector range."),
    ("sim_sensors", "HIT_TOL", "m", "Depth tolerance when checking that a detected object is really visible."),
    ("sim_sensors", "MIN_HITS", "samples", "Of 25 depth samples inside an object's box, at least this many must match."),
]

# (name, value, unit, meaning, source)
INLINE_CONSTANTS = [
    ("INTERACTION_RANGE_M", INTERACTION_RANGE_M, "m",
     "Maximum distance at which pick_up still tries to grab an object whose aim did not settle.",
     "robot_dsl.p_pick_up (inline)"),
    ("APPROACH_REACH_M", APPROACH_REACH_M, "m",
     "goto_object stands where the camera is about this far from the object.",
     "robot_dsl.p_goto_object (inline)"),
    ("MAX_WAIT_S", MAX_WAIT_S, "s", "Longest single wait().", "robot_dsl.p_wait (inline)"),
]

LANGUAGE = {
    "summary": ("A small safe subset of Python. Programs are plain text, validated with the ast module and "
                "run by a custom interpreter (no eval / exec). Commands and sensors are called like functions."),
    "subset_of": "python",
    "allowed": [
        "numbers, True/False, \"strings\" (object names)",
        "variables; + - * / // %",
        "comparisons; and / or / not",
        "if / elif / else",
        "while",
        "for i in range(a[, b[, c]])",
        "break, continue",
        "def f(a, b): ... return x  (top level only, plain positional parameters)",
        "calls to the commands and sensors listed in this reference",
    ],
    "forbidden": [
        "lists, tuples, dicts, attribute access",
        "import, print, lambda, comprehensions",
        "keyword arguments; default values in def",
        "nested function definitions; while-else / for-else",
        "variable or function names equal to a command name, or starting with '__'",
    ],
}

COORDINATES = ("The robot's own map frame, in metres. Start position = (0, 0); +y = the initial heading; "
               "+x = the initial right. heading() is in degrees: 0 = initial heading, positive = clockwise "
               "(to the right). Relative angles: positive = right, negative = left. Camera pitch: positive = down.")

EXAMPLES = [
    {"command": "go to the other end of the room",
     "program": "scan()\nturn_right(most_open_direction())\nmove_until_blocked()"},
    {"command": "walk around the whole room", "program": "explore()"},
    {"command": "take the remote and put it on the coffee table",
     "program": ("if pick_up(\"RemoteControl\"):\n    if not put_on(\"CoffeeTable\"):\n"
                 "        put_on(\"SideTable\")"),
     "note": "Tries a second surface when the first one fails."},
    {"command": "go up to the wall, turn left, go 2 metres",
     "program": "move_until_blocked()\nturn_left(90)\nmove_forward(2)"},
    {"command": "walk a 1 metre square",
     "program": "for i in range(4):\n    move_forward(1)\n    turn_right(90)"},
    {"command": "approach the sofa",
     "program": "if goto_object(\"Sofa\"):\n    say(\"at the sofa\")"},
]

SENSOR_TEXT = {
    "rgb_camera": {
        "type": "rgb_camera",
        "description": "Forward-facing colour camera, tiltable. Not used by the built-in commands; available to feature extractors.",
        "provides": ["rgb_image"],
        "update": "per_frame",
        "limitations": ["Resolution is chosen per run (see the run's record)."],
    },
    "depth_camera": {
        "type": "depth_camera",
        "description": "Depth image aligned with the camera. Source of the occupancy map.",
        "provides": ["depth_m"],
        "update": "per_frame",
        "limitations": [
            "Only depth points between 0.20 m and 1.60 m above the floor become obstacles; lower points are floor.",
            "Unknown cells nearer than 0.6 m are not treated as obstacles (near blind spot).",
            "Map holds only what has been looked at; clearance() beyond unseen space reports the unknown boundary.",
            "Behaviour on transparent or reflective surfaces (glass, mirrors) has not been verified.",
        ],
    },
    "object_detector": {
        "type": "object_detector",
        "description": "Reports visible objects as class label + image position + measured depth; position and bearing are computed by the robot.",
        "provides": ["label", "pixel_position", "depth_m", "bearing_deg", "range_m"],
        "update": "on_demand",
        "limitations": [
            "Never reports walls, floors, ceilings, rooms, doorways or door frames: doors and windows cannot be found with the detector.",
            "Any class whose name starts with Wall, Floor, Ceiling, Room, Doorway or Doorframe is dropped, which also hides FloorLamp.",
            "An object must have at least 2 of 25 depth samples inside its depth range to count as visible; thin or tiny objects can be missed.",
            "The object currently held is not reported.",
            "Gives class names only, no state (open/closed, on/off) and no material.",
        ],
    },
    "odometry": {
        "type": "odometry",
        "description": "Pose relative to the start pose: x, y, heading, camera pitch.",
        "provides": ["x", "y", "heading_deg", "pitch_deg"],
        "update": "per_frame",
        "limitations": ["No absolute localisation: coordinates are relative to the start pose of this run."],
    },
    "gripper": {
        "type": "gripper",
        "description": "Knows which object (class label) is currently held, or nothing.",
        "provides": ["held_label"],
        "update": "per_frame",
        "limitations": ["Holds at most one object."],
    },
}

LOCOMOTION = {
    "type": "abstract",
    "holonomic": True,
    "notes": ("Idealised mobile base that can also strafe sideways. No step height, slope, surface or "
              "traction limits are modelled, so none are declared: they are UNKNOWN, not unlimited. "
              "They must be filled in for a real robot before traversability can be derived from "
              "the environment's floor properties."),
}

MANIPULATION = {
    "end_effector": "single-object gripper acting on whatever is under the crosshair",
    "max_held_objects": 1,
    "actions": ["pick_up", "put_on", "drop", "interact"],
}

# --------------------------------------------------------------------------------------
# Failure modes. 'raised_by' is derived from the primitives that list the code.
# --------------------------------------------------------------------------------------
ERRORS = {
    "collision_blocked": {
        "description": "The base bumped into something and stopped.",
        "signal": "The movement command returns False; a robot note says the movement stopped. The blocked cell is marked as an obstacle.",
        "recoverable": True,
        "recovery_hints": ["scan() and re-plan with goto()", "Try another direction (most_open_direction())."],
    },
    "path_not_found": {
        "description": "No path to the target exists on the current map.",
        "signal": "goto (and commands built on it) return False; note 'path not found'.",
        "recoverable": True,
        "recovery_hints": ["explore() to reveal more of the map, then try again."],
    },
    "goto_gave_up": {
        "description": "Navigation kept hitting obstacles (4 times) or ran out of planning steps (80).",
        "signal": "goto (and commands built on it) return False; note about repeated blocking or step limit.",
        "recoverable": True,
        "recovery_hints": ["scan(), then retry with a larger tolerance or another target."],
    },
    "object_not_found": {
        "description": "The object class is not in memory and was not found while searching (or, for aim, is not in memory).",
        "signal": "find / goto_object / pick_up / put_on return False with a note naming the object; aim returns False without a note.",
        "recoverable": True,
        "recovery_hints": ["explore() fully, then find() again.", "Try a more general class name (substring match)."],
    },
    "object_not_in_memory": {
        "description": "A memory query was made about an object the robot has never seen.",
        "signal": "The program stops with an error ('not in memory').",
        "recoverable": False,
        "recovery_hints": ["Guard with known(name) or call find(name) first."],
    },
    "no_standing_spot": {
        "description": "No reachable position next to the object could be found.",
        "signal": "goto_object returns False; note that the robot could not get next to the object.",
        "recoverable": True,
        "recovery_hints": ["Approach from another side with goto(x, y) using obj_x / obj_y."],
    },
    "aim_failed": {
        "description": "The crosshair could not be placed on the object.",
        "signal": "aim returns False; note that aiming at the object failed.",
        "recoverable": True,
        "recovery_hints": ["Move closer, scan(), then aim again."],
    },
    "hands_full": {
        "description": "Cannot pick up: the gripper already holds an object.",
        "signal": "pick_up returns False; note 'hands full'.",
        "recoverable": True,
        "recovery_hints": ["put_on() a surface or drop() first."],
    },
    "hands_empty": {
        "description": "Cannot place: nothing is held.",
        "signal": "put_on returns False; note 'hands empty'.",
        "recoverable": True,
        "recovery_hints": ["pick_up() something first."],
    },
    "pick_failed": {
        "description": "The grab was attempted but nothing ended up in the gripper.",
        "signal": "pick_up returns False; note that the object could not be picked up.",
        "recoverable": True,
        "recovery_hints": ["aim() again from a different distance."],
    },
    "place_failed": {
        "description": "The place was attempted but the object is still in the gripper.",
        "signal": "put_on returns False; note that it could not be put on the surface.",
        "recoverable": True,
        "recovery_hints": ["Try another surface."],
    },
    "invalid_argument": {
        "description": "A command received an argument of the wrong type or an invalid value.",
        "signal": "The program stops with an error.",
        "recoverable": False,
        "recovery_hints": ["Fix the program."],
        "raised_by_extra": ["*"],
    },
}

# --------------------------------------------------------------------------------------
# Primitives
# --------------------------------------------------------------------------------------
def p(name, typ="number", desc="", unit=None, default=None, optional=False):
    d = {"name": name, "type": typ}
    if desc:
        d["description"] = desc
    if unit:
        d["unit"] = unit
    if optional or default is not None:
        d["optional"] = True
    if default is not None:
        d["default"] = default
    return d


def prim(kind, summary, params=(), ret="none", ret_desc="", ret_unit=None, pre=(), eff=(), fails=(),
         notes=""):
    returns = {"type": ret}
    if ret_desc:
        returns["description"] = ret_desc
    if ret_unit:
        returns["unit"] = ret_unit
    d = {"kind": kind, "summary": summary, "params": list(params), "returns": returns}
    if pre:
        d["preconditions"] = list(pre)
    if eff:
        d["effects"] = list(eff)
    if fails:
        d["failure_modes"] = list(fails)
    if notes:
        d["notes"] = notes
    return d


def _walk_prim(direction, word):
    return prim(
        "action",
        f"Move {word} by m metres without turning, in 0.10 m steps. A negative m moves the opposite way.",
        [p("m", desc="Distance to move.", unit="m")],
        "boolean", "True if the whole distance was covered; False if the base bumped into something.",
        eff=[f"Position changes by up to m metres {direction}.",
             "On a collision the cell in that direction is marked as an obstacle."],
        fails=["collision_blocked"])


APPROACH_FAILS = ["object_not_found", "no_standing_spot", "path_not_found", "goto_gave_up"]
_NAME = "Object class name (case-insensitive substring match, e.g. \"Table\" matches any table)."

PRIMITIVES = {
    "move_forward": _walk_prim("along the heading", "forward"),
    "move_backward": _walk_prim("opposite to the heading", "backward"),
    "move_left": _walk_prim("to the left of the heading", "sideways to the left"),
    "move_right": _walk_prim("to the right of the heading", "sideways to the right"),
    "turn_right": prim("action", "Rotate in place clockwise, in 4 degree steps. A negative angle turns left.",
                       [p("deg", desc="Angle to turn.", unit="deg")],
                       eff=["Heading increases by deg."]),
    "turn_left": prim("action", "Rotate in place counter-clockwise, in 4 degree steps. A negative angle turns right.",
                      [p("deg", desc="Angle to turn.", unit="deg")],
                      eff=["Heading decreases by deg."]),
    "look_down": prim("action", "Tilt the camera down relative to its current tilt. A negative angle tilts up.",
                      [p("deg", desc="Angle to tilt.", unit="deg")],
                      eff=["Camera pitch increases by deg."],
                      notes="Not range-checked here; use set_pitch for an absolute, clamped tilt."),
    "look_up": prim("action", "Tilt the camera up relative to its current tilt. A negative angle tilts down.",
                    [p("deg", desc="Angle to tilt.", unit="deg")],
                    eff=["Camera pitch decreases by deg."],
                    notes="Not range-checked here; use set_pitch for an absolute, clamped tilt."),
    "set_pitch": prim("action", "Set the absolute camera tilt, clamped to the pitch range (-30 up .. +60 down).",
                      [p("deg", desc="Target pitch; positive = down.", unit="deg")],
                      eff=["Camera pitch becomes the clamped target."]),
    "move_until_blocked": prim(
        "action",
        "Walk forward until the depth sensor shows an obstacle closer than 0.45 m, a collision occurs, or max_m is covered.",
        [p("max_m", desc="Maximum distance to walk.", unit="m", default=30.0)],
        "number", "Distance actually walked.", "m",
        eff=["Tilts the camera to the navigation pitch (30 deg) if it looks too far up.",
             "Position advances along the heading; map is updated while walking."],
        notes="Never fails: it returns the distance walked, which may be 0."),
    "scan": prim("action", "Rotate 360 degrees in place to update the map and object memory.",
                 eff=["Tilts the camera to the navigation pitch if needed.",
                      "Map and object memory include everything visible from this spot."]),
    "explore": prim(
        "action",
        "Repeatedly drive to the nearest unexplored boundary and scan there, until no reachable unknown area is left.",
        [p("max_steps", desc="Maximum number of boundaries to visit.", default=40)],
        "boolean", "True if nothing reachable remains unexplored.",
        eff=["The robot moves around; map and object memory grow."],
        notes="Returns False if max_steps ran out while unexplored boundaries remain."),
    "goto": prim(
        "action",
        "Plan a path on the map to (x, y) and drive there, re-planning when something blocks the way.",
        [p("x", desc="Map x.", unit="m"), p("y", desc="Map y.", unit="m"),
         p("tol", desc="Arrival tolerance (at least 0.1).", unit="m", default=0.25)],
        "boolean", "True if the robot ended within tol of the target.",
        eff=["Robot position moves toward (x, y); map is updated on the way."],
        fails=["path_not_found", "goto_gave_up"],
        notes="Unknown cells count as passable while planning, so the plan can change as the map fills in."),
    "face": prim("action", "Turn in place toward the map point (x, y).",
                 [p("x", desc="Map x.", unit="m"), p("y", desc="Map y.", unit="m")],
                 "boolean", "Always True.", eff=["Heading points at (x, y)."]),
    "find": prim(
        "action",
        "Make sure an object class is in memory; if not, scan and explore until it has been seen.",
        [p("name", "object_name", _NAME), p("max_steps", desc="Maximum number of boundaries to visit.", default=30)],
        "boolean", "True if an object of that class is in memory afterwards.",
        eff=["May move the robot while searching."], fails=["object_not_found"]),
    "goto_object": prim(
        "action",
        "Walk next to the nearest remembered object of that class (searching first if it is unknown) and face it.",
        [p("name", "object_name", _NAME),
         p("stand", desc="Preferred distance from the object; reduced if needed to stay within reach (min 0.35).",
           unit="m", default=0.9)],
        "boolean", "True if the robot stands next to the object.",
        eff=["Robot ends within reach of the object, facing it."], fails=APPROACH_FAILS),
    "aim": prim(
        "action",
        "Face a remembered object and tilt the camera until the crosshair is on it.",
        [p("name", "object_name", _NAME)],
        "boolean", "True if the crosshair is on an object of that class.",
        pre=["The object class is in memory."],
        eff=["Heading and camera pitch change."],
        fails=["object_not_found", "aim_failed"],
        notes="Returns False without a note when the object is not in memory."),
    "pick_up": prim(
        "action",
        "Find the object, walk next to it, aim at it and pick it up.",
        [p("name", "object_name", _NAME)],
        "boolean", "True if an object is held afterwards.",
        pre=["The gripper is empty."],
        eff=["The object is held and removed from object memory."],
        fails=["hands_full", "pick_failed", "aim_failed"] + APPROACH_FAILS,
        notes="Tries the grab even when aiming did not settle, as long as the object is within 1.4 m."),
    "put_on": prim(
        "action",
        "Carry the held object to a surface or furniture and put it down there.",
        [p("name", "object_name", _NAME + " Names the surface, not the held object.")],
        "boolean", "True if the gripper is empty afterwards.",
        pre=["An object is held."],
        eff=["The held object is placed on the surface."],
        fails=["hands_empty", "place_failed", "aim_failed"] + APPROACH_FAILS),
    "interact": prim(
        "action", "Act on whatever is under the crosshair (pick up, put down, open, toggle).",
        eff=["The object under the crosshair changes state, or is picked up / put down."]),
    "drop": prim("action", "Drop the held object where the robot stands.",
                 eff=["The gripper becomes empty."]),
    "wait": prim("action", "Do nothing for the given time (at most 30 s).",
                 [p("sec", desc="Duration.", unit="s")]),
    "say": prim("io", "Report a message (text or number) to the user. It is recorded in the robot's notes.",
                [p("value", "string", "Text or number to report.")]),

    "front": prim("sensor", "Free distance straight ahead, up to the nearest obstacle or unknown space.",
                  ret="number", ret_desc="Free distance, up to 10 m.", ret_unit="m",
                  notes="Only reliable in directions the robot has already looked at."),
    "back": prim("sensor", "Free distance straight behind.", ret="number", ret_desc="Free distance, up to 10 m.",
                 ret_unit="m", notes="Only reliable in directions the robot has already looked at."),
    "left": prim("sensor", "Free distance to the left.", ret="number", ret_desc="Free distance, up to 10 m.",
                 ret_unit="m", notes="Only reliable in directions the robot has already looked at."),
    "right": prim("sensor", "Free distance to the right.", ret="number", ret_desc="Free distance, up to 10 m.",
                  ret_unit="m", notes="Only reliable in directions the robot has already looked at."),
    "clearance": prim("sensor", "Free distance in any direction relative to the heading.",
                      [p("angle", desc="Relative direction; positive = right.", unit="deg")],
                      "number", "Free distance, up to 10 m.", "m",
                      notes="Only reliable in directions the robot has already looked at."),
    "most_open_direction": prim("sensor", "Direction with the longest free distance on the map.",
                                ret="number", ret_desc="Relative angle; positive = right.", ret_unit="deg",
                                notes="Scans in 10 degree steps; on ties the direction closest to straight ahead wins."),
    "see": prim("sensor", "Is an object of that class visible right now?",
                [p("name", "object_name", _NAME)], "boolean", "True if currently visible."),

    "known": prim("query", "Is an object of that class in memory?",
                  [p("name", "object_name", _NAME)], "boolean", "True if remembered."),
    "obj_x": prim("query", "Map x of the nearest remembered object of that class.",
                  [p("name", "object_name", _NAME)], "number", "Map x.", "m",
                  pre=["The object class is in memory (check known() first)."],
                  fails=["object_not_in_memory"]),
    "obj_y": prim("query", "Map y of the nearest remembered object of that class.",
                  [p("name", "object_name", _NAME)], "number", "Map y.", "m",
                  pre=["The object class is in memory (check known() first)."],
                  fails=["object_not_in_memory"]),
    "distance_to": prim("query", "Distance from the robot to the nearest remembered object of that class.",
                        [p("name", "object_name", _NAME)], "number", "Distance.", "m",
                        pre=["The object class is in memory (check known() first)."],
                        fails=["object_not_in_memory"]),
    "bearing_to": prim("query", "Direction of the nearest remembered object relative to the heading.",
                       [p("name", "object_name", _NAME)], "number", "Relative angle; positive = right.", "deg",
                       pre=["The object class is in memory (check known() first)."],
                       fails=["object_not_in_memory"]),
    "holding": prim("query", "Class name of the held object.", ret="string",
                    ret_desc="Class name, or an empty string when the gripper is empty."),
    "pos_x": prim("query", "Robot x in the map frame.", ret="number", ret_unit="m"),
    "pos_y": prim("query", "Robot y in the map frame.", ret="number", ret_unit="m"),
    "heading": prim("query", "Robot heading: 0 = initial heading, positive = clockwise.",
                    ret="number", ret_unit="deg"),
    "camera_pitch": prim("query", "Camera tilt: positive = down.", ret="number", ret_unit="deg"),

    "abs": prim("math", "Absolute value.", [p("a")], "number"),
    "min": prim("math", "Smallest of 2 to 4 numbers.",
                [p("a"), p("b"), p("c", optional=True), p("d", optional=True)], "number"),
    "max": prim("math", "Largest of 2 to 4 numbers.",
                [p("a"), p("b"), p("c", optional=True), p("d", optional=True)], "number"),
    "round": prim("math", "Round to n decimal places.", [p("a"), p("n", default=0)], "number"),
    "int": prim("math", "Truncate toward zero.", [p("a")], "number"),
    "sqrt": prim("math", "Square root.", [p("a")], "number"),
    "sin": prim("math", "Sine of an angle in degrees.", [p("a", unit="deg")], "number"),
    "cos": prim("math", "Cosine of an angle in degrees.", [p("a", unit="deg")], "number"),
    "atan2": prim("math", "Angle of the vector (x, y) in degrees.", [p("y"), p("x")], "number",
                  ret_unit="deg"),
    "distance": prim("math", "Euclidean distance between two points.",
                     [p("x1", unit="m"), p("y1", unit="m"), p("x2", unit="m"), p("y2", unit="m")],
                     "number", ret_unit="m"),
}
