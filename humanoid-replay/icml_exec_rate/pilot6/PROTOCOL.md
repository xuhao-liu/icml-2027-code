# Pilot 6: what does the body still need from the later denoising steps? (fixed 2026-12-26 before any result)
Question. A 1B text-to-motion flow model (HY-Motion-1.0, 50 Euler steps, guidance 5) feeds a frozen tracker on a G1. Two separate claims are tested on the same samples.
 Claim P (preview): whether the robot will fall is already decided early in denoising, so bad candidates of a best-of-N search can be dropped early.
 Claim E (early exit): the last steps only add detail that the body does not reproduce, so they can be skipped.
Data: the 200 prompts of confirm_v11 (5 s motions), 4 new noise seeds each (800 noises). For every noise:
 full: 50 steps. exit-t: the one-step endpoint estimate x + (1-t) v taken from the same 50-step path at t = .1 .2 .3 .4 .5 .6 .7 .8 .9. few-K: a separate Euler run with K = 4 6 8 12 25 steps from the same noise.
 All go through the same decoder, GMR retargeting and ground alignment as before, then HoloMotion v2.0 on GPU (physical card 2 or 3 only).
Fall: pelvis height off by more than 25 cm or tilt off by more than 1 rad from the reference. Every clip is run in 3 worlds with 0.01 rad start noise; the clip counts as failed if at least 2 of 3 fall. The label of a noise is the verdict of its full sample.
Ceiling: the full sample checked again with 3 new noises.
Claim P numbers: AUROC and information I(label; score)/H(label) of the preview score, where score = mean over worlds of the worst height/tilt ratio before the end; by prompt-grouped cross-fitted logistic regression.
 PASS P if (a) full samples fail between 8% and 50%; (b) some exit-t with t <= .4 has AUROC >= .90; (c) it beats few-K at the same number of network calls (exit .1/.2/.3/.4 costs 5/10/15/20 calls) by at least .05 AUROC, or the few-K preview itself is the method and P is not new; (d) it beats the kinematic score of the same preview (no physics) by at least .05 AUROC.
Claim E numbers: body-point distance (heading-aligned) of the reference to the full reference, and of the execution to the execution of the full sample; floor = distance between two executions of the full sample.
 PASS E if some exit-t with t <= .7 has reference distance >= 2 x floor, execution distance <= 1.25 x floor, and a fall rate within 2 points of full; and no few-K run with the same number of calls does as well.
If neither passes, stop. If only (c) or the last clause of E fails, the honest reading is "few-step sampling is already enough", and the line stops too.
Changes before any result (2026-12-26 02:36): network in bf16 (1.07 s per call of 24 samples on shared card 3, against 2.88 s in fp32). Single velocities differ by 8 to 12% relative rms, the final 12-step sample by 3%; all arms use bf16. The few-step arms are 4, 8 and 12 steps only (6 and 25 dropped for time). Exits .1/.2 are compared with few-4/8 and exits .3/.4 with few-12, which gives the exits slightly more calls, except that exit .1 (5 calls) faces few-4.

Side check on the 3072 existing 50-step fp32 clips (stick.py, card 2): HoloMotion v2.0 falls on 14.2% of clips; three worlds disagree on only 1.1% of clips; 77% of the failure variance lies between prompts. Of 192 prompts, 143 never fall in 16 seeds, 12 always fall, 37 are mixed. So (i) the prompt alone predicts most falls, and any preview AUROC must be read within prompts; (ii) trying another seed until one holds needs little more than one sample for most prompts, so pruning a best-of-N search (claim P) has little practical value whatever its AUROC. Claim P is dropped for that reason. Claim E continues on the first 192 noises.

Result on the first 192 noises (192 prompts, seed 0; track.log), 2026-12-26 03:04.
Claim E: FAILED. No exit with t <= .7 meets it: at t = .7 the reference differs from the full one by 0.87 cm (0.6 x floor, needed >= 2 x) and the execution by 2.74 cm (1.78 x floor, needed <= 1.25 x). Even at t = .9 the execution differs by 1.5 x floor. The body does not hide the late detail.
Claim P (already dropped): the preview after 5 calls has AUROC .969, but the kinematic score of the same preview has .964, so clause (d) fails as well; within-prompt numbers were not computed. Fall rates barely depend on the exit time (15.6 to 18.8% against 16.1%); few-step runs give a different motion (11 to 14 cm away) and fall 17 to 23%.
Verdict: both claims fail, line stopped. The sampler was stopped after about 260 of 800 noises.
