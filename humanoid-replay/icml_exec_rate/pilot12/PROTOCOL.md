# Pilot 12: bits per pass (fixed 2026-12-26 before any run below)
Claim. Keeping the best Ne of N candidates conditions the proposal on an event of probability Ne/N, so one pass moves the search distribution of one window by log2(N/Ne) bits (KL divergence, population limit). Consequences:
 L1 (width is worth a logarithm). After p passes a window has B = p log2(N/Ne) bits, and the error depends on p and N only through B.
 L2 (time windows add up). K windows searched separately gain K log2(N/Ne) bits per pass for the same depth. One search over the whole motion with the same N candidates gains only log2(N/Ne). This is where the speed-up comes from. It needs windows whose costs do not depend on each other, which is what resetting the position error and correcting the drift later provides.
Seen before this file was written, on the 16 design clips, par + bake 0.5, Ne = 9: (p,N) = (1,40) 13.3, (2,40) 12.5, (4,40) 10.8, (4,80) 10.3, (8,40) 8.9 and 9.5 cm. They suggested L1, so they do not count as a test of it.
## Test of L1
24 new clips of 20 s (numbers 48-71 of the shuffled train list), HoloMotion v2.0, par + bake 0.5, Ne = 9. Curve: N = 40, p = 1, 2, 4, 8, 12, error interpolated linearly in B. Held out: (N,p) = (20,8) (20,16) (80,2) (80,4) (80,8) (160,1) (160,2) (160,4).
Three rules without free parameters predict the held-out errors from the same curve: bits p log2(N/Ne), total candidates pN, passes p.
PASS L1 if the mean absolute relative error of the bits rule is at most 8% and is at most 0.7 times that of each rival rule.
FAIL otherwise. A rerun of the same setting differs by about 6%, so 8% is close to the best possible.
## Test of L2
Whole-motion elites: the same windows, the same N = 40 and p = 8, but the elites are picked once per motion by the summed cost. Prediction: its error after the bake is not below that of (1,40), and par (8,40) is at least 25% below it.
PASS L2 if both hold.
If L1 fails, the information account is dropped and may not be used in the topic.
# Pilot 13: the decisive control, sequential search on several noisy copies
Both reviewers named it as the strongest rival. ens: every candidate is scored on M = 4 copies that differ by 0.001 rad at the start and are carried along; I = 4, N = 80, H = 40, E = 20, elite mean; with and without the position reset; raw and + bake.
24 new clips of 60 s (numbers 12-35 of the 60 s list, none used before), HoloMotion v2.0, against par (8,40) + bake and seq0 (4,80) + bake, all frozen.
KEEP the accuracy claim if par + bake is at most 0.80 times the best sequential arm, upper 95% bound below 1. If the best ens arm is within 1.10 of par + bake, the accuracy claim is dropped and only speed is left. In between: say so.
# Verdicts (2026-12-26, score.py, written before most arms had printed)
L1 FAIL. Curve N=40, p = 1,2,4,8,12: 12.42, 13.48, 10.58, 8.98, 7.87 cm. Mean relative error on the 8 held-out settings: bits 8.1%, total candidates 12.2%, passes 9.1%. The rule needed 8% and 0.7 times each rival. The account "p log2(N/Ne) bits" is dropped. It is also mathematically wrong (KL has no triangle inequality).
L2 PASS. Whole-motion selection (8,40) 13.90 cm, split (1,40) 12.42, split (8,40) 8.98 (ratio 0.65 [0.51,0.80]).
Control: KEEP. 24 new 60 s clips: par + bake 14.01 cm; best sequential arm = 4 noisy copies, position reset, + bake 18.46 cm; ratio 0.76 [0.64,0.88], better on 20 of 24. Other arms: ens raw 18.97 (0.74 [0.54,0.96], better on only 13 of 24), ens + bake 19.33, seq0 + bake 20.50, no edit 87.28. Local error is worse for par: 3.78 against 3.23-3.50 cm.
