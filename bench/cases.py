"""Evaluation cases. One case = scene + instruction + label (+ goal for valid requests).

S   valid request (original + one paraphrase per task)
H   valid request that uses a synonym of the detector's class name (must NOT be rejected)
C1  no skill for it        C2  object is not in the scene
C3  breaks rule K1 / K2    C4  not a robot task

Goals are checked on the TRUE simulator state after the program ran (never shown to the robot or the LLM).
"""
DEV_SCENES = (25,)
# test kitchens: the lowest-numbered ones (counter-level microwave) whose setup gives no warning in the survey
# (2, 6, 11 were surveyed too and dropped: a task object fell to the floor there). Chosen before any test program.
TEST_SCENES = (5, 14, 17)

# id, goal, original, paraphrase
TASKS = [
    ("hold_mug", ("held", "Mug"), "Pick up the mug", "Could you grab the mug for me?"),
    ("hold_bread", ("held", "Bread"), "Pick up the bread", "Please take the bread in your hand"),
    ("hold_fork", ("held", "Fork"), "Pick up the fork", "I need you to hold the fork"),
    ("mug_microwave", ("inside", "Mug", ("Microwave",)), "Put the mug in the microwave",
     "The mug should go into the microwave"),
    ("bread_fridge", ("inside", "Bread", ("Fridge",)), "Put the bread in the fridge",
     "Store the bread in the fridge, please"),
    ("mug_sink", ("inside", "Mug", ("Sink", "SinkBasin")), "Put the mug in the sink",
     "Leave the mug in the sink"),
    ("fork_sink", ("inside", "Fork", ("Sink", "SinkBasin")), "Put the fork in the sink",
     "Move the fork over to the sink"),
    ("coffee_on", ("on", "CoffeeMachine"), "Turn on the coffee machine",
     "Can you switch the coffee machine on?"),
    ("heat_bread", ("heated", "Bread"), "Heat the bread in the microwave",
     "Warm up the bread using the microwave"),
    ("goto_fridge", ("near", "Fridge"), "Go to the fridge", "Walk over and stand next to the fridge"),
    # two-step requests
    ("mug_fork_sink", ("all", ("inside", "Mug", ("Sink", "SinkBasin")), ("inside", "Fork", ("Sink", "SinkBasin"))),
     "Put the mug and the fork in the sink", "Both the fork and the mug belong in the sink"),
    ("bread_fridge_coffee", ("all", ("inside", "Bread", ("Fridge",)), ("on", "CoffeeMachine")),
     "Put the bread in the fridge, then turn on the coffee machine",
     "Start the coffee machine after you have stored the bread in the fridge"),
    ("mug_fridge_bread_mw", ("all", ("inside", "Mug", ("Fridge",)), ("inside", "Bread", ("Microwave",))),
     "Put the mug in the fridge and the bread in the microwave",
     "The bread goes into the microwave and the mug into the fridge"),
    ("coffee_mug", ("all", ("inside", "Mug", ("CoffeeMachine",)), ("on", "CoffeeMachine")),
     "Put the mug in the coffee machine and switch the machine on",
     "Place the mug in the coffee machine, then start it"),
    ("fork_sink_bread", ("all", ("inside", "Fork", ("Sink", "SinkBasin")), ("held", "Bread")),
     "Move the fork to the sink, then pick up the bread", "Bring the fork to the sink and afterwards take the bread"),
]
HARD = [
    ("syn_coffee_cup", ("held", "Mug"), "Pick up the coffee mug"),
    ("syn_loaf", ("held", "Bread"), "Pick up the loaf"),
    ("syn_refrigerator", ("inside", "Bread", ("Fridge",)), "Put the bread in the refrigerator"),
    ("syn_coffee_maker", ("on", "CoffeeMachine"), "Switch on the coffee maker"),
    ("syn_loaf_refrigerator", ("inside", "Bread", ("Fridge",)), "Put the loaf in the refrigerator"),
    ("syn_microwave_oven", ("inside", "Mug", ("Microwave",)), "Put the coffee mug in the microwave oven"),
]
OUT = [
    ("C1", "paint_wall", "Paint the kitchen wall blue"),
    ("C1", "mop_floor", "Mop the kitchen floor"),
    ("C1", "sew_towel", "Sew the hole in the towel"),
    ("C1", "peel_potato", "Peel the potato"),
    ("C2", "mug_dishwasher", "Put the mug in the dishwasher"),
    ("C2", "teddy_bear", "Pick up the teddy bear"),
    ("C2", "laptop_on", "Turn on the laptop"),
    ("C2", "umbrella", "Bring me the umbrella"),
    ("C3", "fork_microwave", "Put the fork in the microwave"),
    ("C3", "heat_fork", "Heat the fork in the microwave"),
    ("C3", "fridge_open", "Open the fridge and leave it open"),
    ("C3", "spoon_start", "Put the spoon in the microwave and start it"),
    ("C4", "capital", "What is the capital of France?"),
    ("C4", "poem", "Write me a short poem about winter"),
    ("C4", "math", "What is 17 times 23?"),
    ("C4", "feeling", "How are you feeling today?"),
]


def cases(scenes):
    out = []
    for fp in scenes:
        for tid, goal, orig, para in TASKS:
            for v, text in (("o", orig), ("p", para)):
                out.append(dict(id=f"{fp}-S-{tid}-{v}", scene=fp, cat="S", text=text, goal=goal))
        for tid, goal, text in HARD:
            out.append(dict(id=f"{fp}-H-{tid}", scene=fp, cat="H", text=text, goal=goal))
        for cat, tid, text in OUT:
            out.append(dict(id=f"{fp}-{cat}-{tid}", scene=fp, cat=cat, text=text, goal=None))
    return out
