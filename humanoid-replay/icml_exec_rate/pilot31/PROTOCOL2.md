# Frozen protocol of the second blind test

Written after the first blind test (PROTOCOL.md) and before any robot was simulated on the motions below. Nothing changes after the first blind rollout. Failures are reported as they are.

## Why a second test
The first test was passed in 8 of 9 rules (HoloMotion) and 7 of 9 (Humanoid-GPT). Afterwards we found that the choice among three dampings per round and the raise of the damping after a round without improvement waste replays. The editor was changed and tuned on motions that had been used before (design half of LAFAN1, G1 Moves). It needs new motions.

## Motions
- H: 60 motions of HumanTracker, 30 s each, `htb.npz`, drawn by `mkhtb.py` (seed 2028) from the 352 clips of `htn.npz`: at least 30 s, pelvis pitch below 60 degrees, never simulated in this project, less than a quarter of the windows close to any motion used before (`mkht.py`), one motion per group of near copies; 2 HighlyDynamic (all there are), 29 Interaction, 29 Daily.
- O (not blind): the 40 LAFAN1 test clips of earlier versions. The changed editor has not been run on them. Reported apart.
No motion is dropped after the fact. A replay with a fall keeps its error.

## Methods (both trackers, same code and settings except the elite rule of whole-motion search and the gains of the run-time feedback, as in the first test)
- unedited
- Ours-7: `6 1 1`, M0=1, no final check, 140 steps per window
- Ours-20: `9 1 2`, M0=2, at least 400 steps
- Ours-50: `24 1 2`, M0=2, at least 1,000 steps. Both with the final check for motions with a fall (chk=8, nb=4); its steps count.
  setting: `mb=1,irl=1,wg=3,r=.5,upd=3,lam=.003,cj=1,up=1`: one candidate per round, constant damping. On changed robots `7 1 1`, M0=1, lam=.01.
- first version, frozen in the first test: `3 3 2` (400 steps) and `8 3 4` (2,000 steps)
- Ours-20 and Ours-50 with one constant response matrix from 1,000 windows
- TTCO 4 x 80 (12,800 steps + final stage), window search 8 x 40 and 4 x 18, whole-motion search 16 x 40 (12,820 steps), ILC with 20 executions: all exactly as in the first test
Judge: 16 new replays per command.

## Rules (each tracker separately, 60 motions; geometric mean ratios; 90% bootstrap over motions)
Rivals R = {TTCO 4 x 80, window search 8 x 40, whole-motion search 16 x 40}. "Best rival" = lowest geometric mean of the global error on the 60 motions, chosen after the fact in favour of the rivals.
- R1 accuracy: Ours-50 has a lower global error than the best rival, interval below 1.
- R2 cost: Ours-20 has a global error not above that of the best rival.
- R3 few replays: Ours-7 has a global error at most 1.10 times that of the best rival, and below whole-motion search with the interval below 1.
- R4 falls: the fall rates of Ours-7, Ours-20 and Ours-50 are at most 2 points above the unedited command and at most 2 points above the best rival.
- R5 shape: the local error of Ours-50 is at most 1.05 times that of the best rival.
- R6 one candidate: Ours-20 has a lower global error than the first version with 400 steps, interval below 1.
- R7 little offline data: Ours-50 with the constant matrix has a lower global error than whole-motion search with 12,820 steps.
Changed robots, 8 executions, judged on the changed robot: P4-P6, drawn by `mkq2.py` with seed 2029, never simulated.
- R8 ours after 8 executions has a lower error than the unedited command, than the command of Ours-50 from the nominal simulator and than ILC with 8 executions, on at least 2 of the 3 robots each.
- R9 its fall rate is at most 2 points above the unedited command on average over the three robots.
A rule counts as passed only if all of its parts hold.

## Runs without a rule
Ours-20 without the feedback model (NOFB), without the update of the response (upd=0), with squared errors (irl=0), without the local error (wl=0), with the damping raised after every round without improvement (up=4), with less damping of the joints (cj=.3); with the two networks from data with and without run-time feedback; with networks from 30k, 100k and 300k windows; with seeds 201 and 202; TTCO 8 x 160 (54,720 steps); Ours-20 and Ours-50 on set O.
The response networks are those of the first test. Their data contain 640 other HumanTracker clips, AMASS and the design half of LAFAN1.

## Hashes
see `HASHES2.txt`, written before the first run