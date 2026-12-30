# Frozen protocol of the third blind test

Written before any robot was simulated on the motions below. Nothing changes after the first blind rollout. Failures are reported as they are.

## Why a third test
Referees of the second version raised five points: unequal budgets in the comparison of one and three candidates; no model-based ILC and no planning in the learned model as rivals; no search with eight executions on the changed robots; falls and fragile commands; a final check that spends extra replays. The editor was changed: (1) the errors that enter the solve are shrunk towards zero by a positive-part James-Stein factor from the spread between replays; (2) the damping rises fourfold after a failed round, falls fourfold after a success but not below its start value, and in the last eight rounds it can only rise; (3) with two replays per command, a failed round is followed by two more replays of the current command as long as it has fewer than four; (4) commands are compared by mean score plus half a standard error, the spread pooled over the commands of the motion. It spends exactly its nominal budget, without a final check. Development used the 60 motions of the second test, set O and the robots P0-P6. All of them are now used up.

## Choice of the version
The rule was written down before the runs d8_*, c3_* and those of edit7.py were read: one configuration for both trackers, only the base damping differs on changed robots; at most six runs of edit7.py; development sets = the 60 motions of the second test with 20 replays and set O with 50; admissible = falls at most 1 point above the unedited command on every set and tracker, and at most as many commands with a spread over 50 cm between the judging replays as the second version; among the admissible ones the lowest mean log global error, within 1% the one with fewer options.
Deviation from the first draft: 20 replays were tried only on the 60 motions and 50 replays only on set O, and the robots P4-P6 only for the chosen version (all of them with base damping .03) and one earlier setting on one robot, to save time. The rule of at most six runs was broken, see below.
Eight settings of edit7.py were tried, two more than the rule allowed; the last two were designed after the results of the first six had been read. The blind test is what counts. The first six used a step limit and a score term based on the margin to a fall; none was admissible on every set (the step limit also holds back the repair of a fall, and set O with Humanoid-GPT got 8.4% falls against 5.8% without edits). The seventh dropped them and put the fall penalty back into the spread; the eighth added the rule for the last eight rounds. The eighth is admissible on every set and has the lowest error on every set and tracker among all settings that were admissible there.
Development results of the chosen version, HoloMotion / Humanoid-GPT: 20 replays 6.11 / 8.33 cm, falls 10.0 / 2.1% (unedited 11.7 / 1.7%); set O, 50 replays 7.08 / 21.60 cm, falls 1.4 / 4.4% (unedited 3.9 / 5.8%); 7 replays 6.71 / 9.19 cm; P4-P6 with base damping .03: 9.18, 7.40, 9.25 / 12.15, 8.58, 12.07 cm.
With one replay per command (7 and 8 executions) there are no repeated replays (rule 3) and no shrinkage (no spread to measure).

## Motions
60 motions, first 30 s, HumanTracker, `htc.npz` (sha256 d7339c7b...), drawn by `mkhtc.py` (seed 2030) from the groups of near copies in `htn.npz` that the second test did not use: 29 Interaction (all groups that were left) and 31 Daily. `htn.npz` holds no near copy of any motion used before, including all training motions (`mkht.py`). No index occurs in the training clips or in the second test (`names3.py`).
No motion is dropped after the fact. A replay with a fall keeps its error. Limits to state: same corpus as part of the training data and as the second test.

## Methods (both trackers, budgets are exact, no final check)
- unedited; Ours-7 (140 steps per window), Ours-20 (400), Ours-50 (1,000), three seeds each (100, 201, 202)
- one against three candidates: the same code and options with three dampings per round, 2+3x6 and 2+8x6 replays
- second version without its final check (20 and 50 replays), one seed
- model-based ILC: constant matrix from 1,000 windows, and from all training windows, with the same update and options, 20 replays, its base damping chosen among .001, .003, .01 and .03 on the 60 motions of the second test (.001 with 7.77 cm on HoloMotion, .003 with 15.79 cm on Humanoid-GPT); the first one also without update
- planning in the learned model: one replay, response fixed, 1, 2, 4 or 10 rounds of the same solve on the predicted errors, damping .003, .03 or .3; the best of the twelve settings on the test itself counts, in favour of this rival
- TTCO 4x80 with final stage (13,140), window search 8x40 (13,380), whole-motion search 16x40 (12,820), ILC with 20 executions: as in the second test. Window search 4x18 and the states of whole-motion search after 1, 2, 4 and 8 iterations are reported for the figure
Judge: 64 new replays per command with starts that no optimization has used. Every command is judged alone, and all commands of a motion get the same 64 start perturbations (`J1=1`). Error: mean over the 64; falls: share of the 64.
Robots P7-P11, drawn by `mkq3.py` (seed 2031), eight executions including the unedited one: ours with base damping .03, ILC, model-based ILC with base damping .03, whole-motion search with scale, directions and schedule tuned for eight executions on P4-P6 (18 settings per tracker: 1x7, 2x3 and 3x2 candidates, scale .1, .2, .4, 10 or 40 directions; lowest mean log error: 1x7 with scale .2 and 40 directions on HoloMotion, scale .4 and 10 directions on Humanoid-GPT); the nominal command of Ours-50; unedited.

## Rules (each tracker separately; geometric mean ratios; errors averaged over seeds within a motion; bootstrap over motions within the two kinds)
Bound = upper end of the 90% interval, a one-sided 95% bound. 95% intervals are reported as well.
- R1 (primary) global error of Ours-50 below each of TTCO, window search and whole-motion search: all bounds below 1.
- R2 Ours-20 / window search: ratio at most 1.
- R3 Ours-7 / window search: ratio at most 1.10; Ours-7 / whole-motion search: bound below 1 (kept from the second test, where it failed on HoloMotion).
- R4 falls of Ours-7, -20 and -50: at most 1 point above the unedited command and above window search.
- R5 local error Ours-50 / window search: at most 1.05.
- R6 state-dependent response: Ours-20 / model-based ILC with 20 replays (1,000 windows, with update): bound below 1.
- R7 progress: Ours-20 / second version without final check: bound below 1.
- R8 changed robots: on at least 4 of the 5 robots lower error than all five other commands at once.
- R9 falls there: at most 1 point above the unedited command on average and at most 3 points on the worst robot.
- R10 fragile commands: errors of the first 16 judging replays (as many as in the second test) that spread over more than 50 cm, on at most 1 of the 60 motions for Ours-50 and at most 2 for Ours-20, mean over the seeds, not counting motions where the unedited command does so.
One against three candidates is reported without a rule. After the runs above `mkq3abl.py` runs nine ablations of Ours-20 (one seed) on the same motions: response learned with feedback and from as many windows without, no feedback model in the solve, no update, squared errors, no first term, constant damping, no shrinkage, no repeated replays, rating by the mean, and smaller training sets. They are described without rules. Every failed rule is reported in the main text.

## Hashes
`HASHES3.txt`, written before the first run.