# Final presentation: speaker notes

Deck: `final_presentation.tex` (pdfLaTeX). Every number comes from `results.tex`, which `bench/analyze.py --split test --tex`
generates from the run logs. Do not edit it by hand. Slot: 15 min = talk of at most 12 min + 3 min questions.

Play `figures/demo-side-by-side.mp4` once on the classroom PC before the talk.

## Script (about 12 min)

| Slide | Time | What to say |
|---|---|---|
| Title | 0:15 | Name, Track A / A8, one-line claim. |
| Problem | 0:45 | Three failure types. No robot skill refuses metal in the microwave, so safety must come from a rule we write down. |
| Six levels | 1:15 | Click once per level. "The level is the only thing I change." |
| Question + hypotheses | 0:45 | Read the question. H1 expects the biggest gain at L3. A refusal counts as a failure on valid requests. |
| Related work | 0:35 | ProgPrompt is L1, Safety Chip is L4. No new component here. |
| Setup | 0:40 | Three unseen kitchens. Cases frozen before testing. |
| The AI model | 0:20 | One LLM, used as is. It only writes the program; everything that checks or moves is ordinary code. |
| Method | 0:45 | L1 to L4 check the same program. The rules are not in the prompt. |
| Example | 0:45 | A real case from the logs: invented skill, then door left open, then repaired. |
| Fairness | 0:40 | L4R separates "error message" from "more tries". Intervals resample tasks, because repeats of one task are not independent. |
| Main result | 1:00 | L1 gives the gain. L2 and L3 change nothing. L4 costs success, L5 gets it back. H1 is not supported; say it plainly. |
| Q1 Invalid | 0:30 | Invented skills disappear once the list is in the prompt. |
| Q2 Unsafe | 0:45 | On valid requests the broken rule is K2, the open door. Point at the small table. |
| Q3 Impossible | 0:45 | Absent objects are solved by the prompt. Rule-breaking requests need L4. |
| Demo | 1:15 | Play the video. Tally is measured, live LLM. Several things differ between the robots, so it is qualitative. |
| What the user sees | 0:25 | Left: the LLM refused by itself, as in all live runs. Right: the pre-check, shown with a logged program, because it never had to act live. The banner says who, why, and whether the robot moved. |
| Portable file | 0:20 | One file holds the map and objects. Not tested on another robot. |
| Changes + limits | 0:40 | Say openly: no VirtualHome, no encoder, no K3, and the earlier slide numbers were estimates. |
| Conclusion | 0:20 | Context gives success, rules give safety, repair keeps both. |

## Likely questions

**Your earlier slides had other numbers.** They were estimates and should not have been labelled as measurements. They are
withdrawn. The current numbers come from logged runs in the repository.

**The progress report mentions VirtualHome and an encoder.** Neither is in the delivered system. All results use AI2-THOR.

**If L2 and L3 change nothing, why have them?** With this model the prompt already removes those errors. A post-hoc
analysis of the L0 programs (see the report) shows what L2 stops when the prompt has no context.

**Is a stopped program for a valid request really a false rejection?** By the metric, yes: the request was valid. The report also
gives how many of the stopped programs would have reached the goal, and how many of those without breaking a rule.

**You wrote the rules and the C3 cases yourself. Isn't L4 bound to win?** Partly, yes. The claim covers declared rules only.

**Why does a rule still break at L4 and L5?** The check assumes every skill succeeds. If one fails, the program can skip the
closing step.

**Why LTLf and not assertions?** K2 ("closed again before the end") is about the whole run, not one state.

**One model, three repeats, short tasks?** Yes. L1 is close to the ceiling. A weaker model or longer tasks could show gains for L2 and L3.

**Why this model, and why temperature 0.2?** It was available through our API; the first choice, a Qwen model, had no provider under the
account's data-retention setting. The method does not depend on the model. A low temperature gives less varied programs; the vendor recommends 1, so results at 1 could differ.

**Do the checks use the true simulator state?** No. They use the robot's own object list, class-level affordances and a symbolic start state. Only the scoring reads the simulator.
