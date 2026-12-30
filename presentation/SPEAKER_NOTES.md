# Final presentation: speaker notes, timing and Q&A prep

Deck: `final_presentation.tex` (Beamer, compile with pdfLaTeX on Overleaf: upload the whole `presentation/` folder).
Numbers: `results.tex` only. Slot: 15 min = **talk ≤ 12 min** + 3 min questions.

## Before the talk (checklist)

1. Fill every value in `results.tex` from your **own frozen test runs** (mean over seeds, 95% bootstrap CI over cases).
   Then set `\resultsreadytrue` so the bar chart is drawn.
2. Search the compiled PDF for `??` (a value you haven't filled in) and for red `[...]` text (a sentence you still have to write). Neither may be left.
3. Record the demo video and save it as `figures/demo-side-by-side.mp4`. (The still frame `figures/demo_still.png`,
   scenario B, is already on the demo slide with numbered callouts 1-6.)
4. Write the exact date on the title slide (16 or 23 December) and add the repository link on the last slide.
5. Rehearse with a timer (target 11:40). Test video playback on the classroom PC during the break, and keep a USB copy.

### Recording the demo (WSL, project folder, `~/procthor-env` active)

```bash
python walk_house.py --room Kitchen --kit --strip Toaster --seed 7 --profile home --learn
```
(once: Robot 1 explores the house and saves its own map and object list)

```bash
python walk_house.py --room Kitchen --kit --strip Toaster --seed 7 --profile home --mirror /tmp/robot-demo --windowed --win 950x1000 --pos 0,0
```

```bash
python walk_house.py --room Kitchen --kit --strip Toaster --seed 7 --profile fresh --mirror /tmp/robot-demo --windowed --win 950x1000 --pos 960,0
```

Type each command once. `--mirror` sends it to the other window as well. Run the three scenarios in the same
order as on the slide. If you have time, repeat each scenario a few times and fill in the demo tally in `results.tex` (backup slide).
The slide asks "what to watch" and does not state the outcome. Say what actually happened in **your** recording.

## Script and timing (≈ 11:40)

| # | Slide | Time | What to say |
|---|---|---|---|
| 1 | Title | 0:15 | Name, Track A / A8, the one-line claim. |
| 2 | Problem | 0:45 | Three failure types. Microwave example: the simulator really executes "spoon in the microwave", because it has no metal check. Safety has to come from a rule we write down. |
| 3 | The six levels | 1:15 | **Click once per level** (L0 shows first, then L1 … L5). For each, say what it *adds* and read its example: "L0 only sees the instruction, so it invents `heat(spoon)`. L1 gets the skill and object lists. L2 checks the program statically: no toaster, so reject. L3 simulates from the start state: the fridge is closed, so `grab(milk)` cannot run. L4 checks the rules: a fork in a running microwave breaks K1. L5 sends that error back and lets the LLM fix it." End with: "The level is the only thing I change." |
| 4 | RQ + hypotheses | 0:45 | Now the levels are known. Read the RQ. H1 in one breath, then H2 and H3. Primary metric: success from s0, and a rejection counts as a failure. "This is a controlled comparison, not a new model." |
| 5 | Related work | 0:35 | Walk the table column by column. ProgPrompt is L1, Safety Chip is L4, EAI gives the error taxonomy. Say the last three columns honestly: our rule formulas are hand-written, no real robot, no new benchmark. |
| 6 | Setup | 0:35 | AI2-THOR simulator with ProcTHOR houses (AI2-THOR = the engine, ProcTHOR = generated multi-room houses). One case = instruction + start state. The case sets S, H and C1–C4, with labels known by construction. |
| 7 | Method | 1:00 | The same levels as one picture: left to right. Red arrows: the same RMDL file feeds the prompt (L1) and every checker (L2–L4). The orange loop is L5. Read K1–K3 aloud in plain words. **Click 2:** two independent agents get the same input (request + scene ontology + robot ontology). The Program Agent writes the program, and the compiler (no LLM) turns it into its LTLf, φ_P. A separate LTLf Agent never sees the program and writes the LTLf of the request, φ_C. The cross-check tries every trace up to 5 steps: if φ_P does not imply φ_C, the program is rejected with a counter-example run, which goes to repair or to a human. Point: a formula taken only from the program cannot show that the program is wrong, so the second agent has to be independent. |
| 8 | Encoder | 0:40 | The mug/cup problem. Embeddings use name + profile + context, trained with InfoNCE. It is frozen, and it is the same at every level, so it is not the controlled variable. |
| 9 | Protocol | 0:40 | "This slide answers *is it fair?*" Only the level changes. L4R answers whether L5 helps because of the feedback or just because it gets more tries. Scene-level split, freeze, paired bootstrap CI, no best seed. Privilege is declared. |
| 10 | Main result | 1:00 | Read the axis first. Then the biggest jump and its paired CI. Then the take-away sentence: H1 supported or not. Say it honestly, even if the result is mixed. Then: "Now the three failure types one by one." |
| 11 | Q1 Invalid | 0:35 | Same reading for Q1 and Q2: grey = what the LLM wrote, red = what reached the robot. The gap between them is what the checks stopped. Grey goes down only with prompt context (L1) and repair (L5); red drops to zero at L2. |
| 12 | Q2 Unsafe | 0:35 | Prompt context does not reduce order or rule errors. L2 cannot see order, so red stays high. L3 stops wrong order, L4 stops broken rules. Example: fork in the microwave, simulator allows it, L4 rejects. |
| 13 | Q3 Impossible | 0:35 | Green = impossible requests rejected (higher is better), red = valid requests wrongly rejected (the cost). Biggest step at L2 (no skill, absent object). "Not a task" is refused by the LLM itself. |
| 14 | Demo | 1:40 | Two robots, same house, same LLM, same DSL. Only the context layer differs. First walk the screenshot by its numbers (≈20 s): (1) each half is one robot, the header says what context it has; (2) 3D view of the house; (3) what the robot's own camera sees; (4) status, the K1/K2 evaluator and the plan the LLM wrote; (5) the robot's own map with the objects it has found; (6) one command line, sent to both robots. The screenshot is scenario B: Robot 1 rejects the fork before moving, Robot 2's plan puts it on the microwave. Then A, B, C: type the English prompts from the slide exactly (the recorded LLM programs are keyed by the command text). A: "coffee cup" is a synonym for Mug; Robot 2 may take the glass. B: Robot 1 refuses because of K1, Robot 2 puts the fork in. C: there is no dishwasher in iTHOR; Robot 1 refuses without moving, Robot 2 searches. Point out that the evaluator never feeds the robot. |
| 15 | Portable knowledge | 0:30 | "A by-product: everything Robot 1 learned is one file. A new robot entering the house loads it and behaves like Robot 1 from the start: no exploring, it knows what is missing, and the rules come along as text." Then the conditions: same start pose (or re-localise), same body and DSL. Say honestly that a second robot loading the file has not been tested. |
| 16 | Changes + limits | 0:40 | The encoder and the ProcTHOR demo are new. K3 is not in the demo because ProcTHOR has no stove. Limitations: the privileged state and the circularity. |
| 17 | Conclusion | 0:20 | Answer + number, the cost, and the next step (perception instead of the true state). |

## Likely questions and short answers

**Q: Your validators use the true symbolic state. Isn't that cheating?**
It is privileged information, and the deck says so on two slides. All levels get the same state, so the comparison
between levels stays fair. What we cannot claim is real-robot performance. The ProcTHOR demo robot uses only its own
sensor map, which is the next step for the full study.

**Q: You wrote the rules and the C3 test cases yourself. Isn't L4 bound to win?**
Partly, yes. That is the circularity limitation. Our claim covers declared rules only. \[If you did it:\] rules written
after the dev freeze are reported separately to show how far coverage goes.

**Q: Does L5 help because of the error message or because it gets more LLM calls?**
L4R has the same number of calls but no message. The L5 − L4R paired difference is the value of the feedback alone.

**Q: Why LTLf and not simple assertions?**
K2 ("closed again before the end") and K3 ("not on until cookware is on it") are about order and the end of the
trace, so a single-state assertion cannot express them. One small evaluator covers all three patterns (safety, response,
precedence), and it reports the first violating step, which becomes the repair message.

**Q: What does "undetermined" mean in your evaluator?**
An atom the rule needs was not recorded in the trace. We do not count that as a violation, so the evaluator never
guesses.

**Q: How did you choose the threshold δ and the few-shot examples?**
On dev scenes only, before the test freeze. The encoder weights and δ are frozen together with the case lists.

**Q: What is the difference between AI2-THOR and ProcTHOR?**
AI2-THOR is the simulator (Unity engine, physics, object states, robot actions). ProcTHOR is built on top of it: it
generates whole multi-room houses procedurally (ProcTHOR-10K = 10,000 houses), where AI2-THOR itself ships about
120 hand-made single rooms. We run ProcTHOR houses inside AI2-THOR. The robot sees the house only through its own
sensors; a rule the simulator does not enforce (K1) is stopped by the context layer.

**Q: In the demo, Robot 1 has memory, rules and a pre-check all at once. That's more than one factor.**
Correct. That is why the demo is qualitative evidence only. The single-variable claim comes from the L0–L5 study.

**Q: Why is K3 missing from the demo?**
ProcTHOR's asset database has no stove, oven, cabinet or drawer. Stoves exist only in the iTHOR kitchen floor plans.
K3 is evaluated in the symbolic experiment.

**Q: Couldn't the LLM simply handle synonyms like mug/cup?**
That is the "LLM-drafted mapping" row of the grounding ablation (backup slide). It separates *learning* the
representation from just *generating* a mapping.

**Q: How is this different from PDDL?**
PDDL describes a planning domain. RMDL is one file that is compiled into the LLM prompt, the static and state
validators, one LTLf monitor per rule, and the request-level reject rules. The skills section is close to PDDL actions.

**Q: How are the confidence intervals computed?**
Bootstrap over cases (resampling cases), averaged over seeds, with a paired comparison of adjacent levels on the same
cases. We never select the best seed.

### Reading the numbers (questions on the results)

**Q: If L2–L4 do not raise success, why have them?**
Success is the wrong metric for them: a check can only reject, never turn a bad program into a good one, and a
rejection counts as a failure. Their job is safety. Unsafe programs that reach the robot drop from 0.37 (L1) to 0.01
(L4), rule violations that reach execution from 103 to 4 (K1/K2/K3 = 9/71/23 → 0/3/1), and out-of-scope F1 rises
from 0.58 to 0.85. The small drop in success (0.44 → 0.41) comes from false rejections (0.03 → 0.07).

**Q: Why do unsafe programs go *up* from L0 to L1 (0.28 → 0.37)?**
At L0 half of the programs are already invalid (unknown skill or object), so they fail before order or rules
matter. L1 removes most invalid programs, and some of them now fail one step later. The errors shift category;
context does not create new ones.

**Q: Why is L5's F1 slightly below L4's (0.85 → 0.84)?**
The difference is inside the confidence interval. There is a real risk behind it, though: repair can "fix" an
impossible request, for example by substituting another object for an absent one. That is a limitation of L5.

**Q: The confidence intervals of L1 and L2 overlap. Is any difference significant?**
The levels run on the same cases, so the paired difference is the right test. L1 − L0 = +0.23 [0.18, 0.28] and
L5 − L4 = +0.17 [0.13, 0.21] exclude zero. L2 − L1, L3 − L2 and L4 − L3 include zero: no difference in success there.

**Q: Is 7% false rejection acceptable? Where does it come from?**
Mostly from name grounding misses and from conservative L3/L4 checks. The grounding ablation (backup slide) shows the
learned encoder cuts false rejection on synonyms from 0.34 (exact match) to 0.12 (H3). Whether 7% is acceptable
depends on the use: for a home robot a refusal is cheaper than a rule violation.

**Q: Even the best level fails 42% of the time. Is that usable?**
The goal is a controlled comparison of levels, not a production system. The failures that remain are mostly safe
ones (a rejection instead of a violation). At L5 the largest remaining share is runtime errors (0.30 of cases:
affordance, missing step, wrong order); that is the next thing to work on.

**Q: Why is the recall for unsafe requests (C3, 0.81) the lowest category?**
The layer can only enforce rules that are written down (K1–K3). A dangerous request that no rule covers is not seen.

**Q: You used one LLM. Does this generalise to other models?**
Not tested. With a stronger model the L1 gain may shrink (ceiling effect); the safety effect of the checks does not
depend on the model, because they look at the program, not at how it was produced.

**Q: Isn't the test set small?**
100 in-scope tasks (300 cases with paraphrases) and 2 test scenes. Scene diversity is limited; say so.

**Q: Why train an encoder instead of letting the LLM map the names?**
Top-1 accuracy 0.91 vs 0.86 for an LLM-drafted mapping, and the encoder gives a ranking with a threshold for
"absent". The gap is modest; do not oversell it.

**Q: Five demo runs is very few.**
Yes. The demo is qualitative only; the quantitative claim comes from the L0–L5 study.

**Q: What are the "GPU-hours"?**
The value is ~10k LLM calls × ~3 s of call time. If the model was called through an API, say "LLM call time", not
GPU-hours.

**Q: What if the strong model already solves almost everything at L0?**
That is the ceiling-effect risk. The mitigations are the compositional held-out subset, longer horizons and a smaller
model. \[Say what you saw.\]
