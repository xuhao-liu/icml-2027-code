# Frozen protocol of the blind tests, version 8 of the paper

Written before any robot was simulated on the blind motions. Nothing below changes after the first blind rollout. Failures are reported as they are.

## Motions
- L: LAFAN1, `lafB.npz`, positions 96-111 of the fixed shuffle (`other(...,96,16,1500)`), 30 s. Never simulated in this project with either tracker.
- G: G1 Moves, `g1m.npz`, all 43 eligible clips (at least 20 s, pelvis pitch below 60 degrees), 20 s. A different source (dance, karate). Never simulated in this project.
- O (not blind): the 40 LAFAN1 test clips on which the older editor and the older rivals were tested. The new editor has not been run on them. Reported apart.
No motion is dropped after the fact. A replay with a fall keeps its error.

## Methods (both trackers, same code and settings except the elite rule of whole-motion search and the gains of the run-time feedback, fixed on design motions)
All replays with the run-time feedback. All budgets include every simulator step.
- unedited
- Ours-7: `2 3 1`, M0=1, no final check, 140 steps per window
- Ours-20: `3 3 2`, M0=2, no final check, 400 steps
- Ours-100: `8 3 4`, M0=4, final check for motions with a fall, at least 2,000 steps
- the last two with one constant response matrix from 1,000 windows
- whole-motion search: cross-entropy, 40 candidates, 1, 2, 4, 8, 16 iterations (820 to 12,820 steps); HoloMotion elites per window, Humanoid-GPT elites per motion
- window search: 8 x 40 (13,380 steps) and 4 x 18, both with final stage
- TTCO: sequential, 4 iterations x 80 rollouts x 40 steps, 20 executed (12,800 steps), with the same final stage
- ILC: 20 executions (400 steps), kj=kr=kh=.3, best command seen
- Ours-20 repeated with seeds 201 and 202
Judge: 16 new replays per command.

## Rules (each tracker separately, L and G pooled, 59 motions; geometric mean ratios; 90% bootstrap over source files, then clips)
Rivals R = {whole-motion search at 12,820, window search 8 x 40, TTCO}. "Best rival" = lowest geometric mean on the 59 motions, chosen after the fact in favour of the rivals.
- N1 accuracy: Ours-100 has a lower global error than the best rival, and the interval of the ratio is below 1.
- N2 cost: Ours-20 has a global error at most 1.10 times that of the best rival.
- N3 falls: the fall rate of Ours-20 and of Ours-100 is at most 2 points above the unedited command and at most 2 points above the best rival.
- N4 shape: the local error of Ours-100 is at most 1.05 times that of the best rival.
- N5 offline cost: Ours-100 with the constant matrix has a lower global error than whole-motion search at 12,820.
Set G only (43 motions), one round, `info.py`, median over motions of the share of the ideal step that is left:
- N6 few signed numbers: four signed projections per window leave at most 5%, one leaves more than 10%.
- N7 scores: every scored learner, also with 64 further replays, leaves more than 50%, and its error after the round is above that of the signed vectors.
Changed robot, set G, 8 executions, judged on the changed robot. Four robots: P0 was used for design; P1-P3 were drawn by `mkq.py` with seed 2027 and never simulated. Edits are computed with the response of the nominal robot.
- N8 ours after 8 executions has a lower error than the unedited command, than the command optimized in the nominal simulator (Ours-100) and than ILC with 8 executions, on at least 3 of the 4 robots each.
- N9 its fall rate is at most 2 points above the unedited command on average over the four robots.

A rule counts as passed only if all of its parts hold. The numbers of all runs are written to `bl_*.json`.

## Runs without a rule
On set G: the editor at 400 steps without the feedback model (NOFB), without the update of the response, with squared errors, without the local error; with response networks trained on 30k, 100k and 300k windows; with two networks of equal size from equally many windows (about 147k and 100k), whose branches ran with (fb) and without (nf) the run-time feedback; whole-motion search with 32 and 64 iterations (51,220 steps). Set O with Ours-20 and Ours-100.
The response data contain the design half of LAFAN1 (`lafA.npz` without its 40 tuning clips), AMASS and HumanTracker; no file of `lafB.npz` and nothing of G1 Moves.

## Hashes
see `HASHES.txt` (written by `sha256sum` before the first run)