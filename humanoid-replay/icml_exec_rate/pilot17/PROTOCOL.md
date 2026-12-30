# Pilot 17: bits of localization at equal error (fixed 2026-12-26 before any run on these clips)
This is the fourth attempt to give information theory a measurable role (failed: pilot 12 L1, pilot 15 test 1, pilot 16 R4). The claim was suggested by the curves of pilot 16 on clips 12-35, so it is tested here on 24 new 60 s clips, numbers 36-59, HoloMotion v2.0.
Commands, made with unchanged settings: P = par (8,40) + bake 0.5; E = ens0 (4 it., 80 samples, 4 noisy copies, position reset) + bake; S = seq0 (4 it.) + bake. Fixes as in pilot 16 (every 5 s, blended over 1 s). Grids 10, 20, 30, 45, 70, 100 cm, plus no fixes and exact fixes.
T1 (main): at the error that E reaches with the 20 cm grid, P needs at most 1/3 of E's bits, 95% upper bound at most 0.6; the same against S. P's rate is read off its curve by interpolating log rate against error; if P is already better at its lowest rate, that lowest rate is used, which can only make the ratio look larger.
T2 (replication of the control): without fixes the mean world error of P is at most 0.85 of the better of E and S, 95% upper bound below 1.
T3: P with the 20 cm grid is within 1.10 of P with exact fixes at no more than 0.3 bit/s per axis.
T4: the spread of P without fixes grows with an exponent of 0.9 to 1.2, and no arm beats the bound W/(2 ln2 R).
Information theory has a measured role in the topic if T1, T3 and T4 hold. If T1 fails, it is reported to the user as failed, with no fifth attempt on this idea.

# Amendment (2026-12-26 09:31, before f.log exists: the searches are still running and no fix has been run on these clips)
Both reviewers found faults in pilot 16's measure. Changes:
1. The bound W/(2 ln2 R) is the infinite-horizon one. For a motion of length T that starts at a known position it is wrong at low rates: with R = 0 the mean squared error is only W T/2. T4 now uses reverse water-filling over [0,T]: eigenvalues W T/(pi^2 (k-1/2)^2), distortion sum of min(theta, eigenvalue), bits sum of 1/2 log2(eigenvalue/theta). The statement "2.5-3.9 times above the bound" of pilot 16 is withdrawn, and R2 of pilot 16 is void at the low rates.
2. Rate = code length on clips the code was not fitted on (leave one clip out, add-1/2 smoothing over the symbols -20..20), not the plug-in entropy. T1 and T3 use this rate.
3. T1b, added because a fixed period of 5 s puts the sequential command near its floor and inflates the ratio: the same grids also with fixes every 2 s and every 10 s for P, E and S. For each method the envelope is the lowest error over all settings with at most a given rate. At the error that the sequential envelope reaches at 0.1 bit/s per axis, P must need at most 1/2 of that rate, 95% upper bound at most 0.8, against E and against S. Clips are resampled in pairs, settings are chosen again in each resample.
A measured role of information theory now needs T1, T1b, T3 and T4.

# Second tracker (written 2026-12-26 10:13, before any fix run on it; its searches had printed par 37.9 cm and ens0 61.3 cm)
Humanoid-GPT, 24 clips of 60 s, numbers 12-35, commands from pilot11/h60, same grids and periods. Same rules, separate verdict.

# Verdict, HoloMotion v2.0 (2026-12-26)
T1 FAIL: bits of P over bits of E at E's 20 cm error (8.46 cm) 0.236 [0.021,0.673]; against S (9.25 cm) 0.079 [0.011,0.411]. The point values are inside the rule (1/3), the upper bound against E is not (0.6 allowed).
T1b PASS: 0.028 [0.017,0.413] and 0.028 [0.016,0.347]. Read with care: at the error the sequential envelope has at 0.1 bit/s (10.57 cm), P needs almost nothing because it has 11.04 cm without any fix.
T2 PASS: 12.60 cm against 17.32 (E) and 16.97 (S), ratio 0.74 [0.61,0.90], better on 21 of 24. T3 PASS: 1.07 at 0.178 bit/s. T4 PASS: exponent 1.09 [1.06,1.11], no arm below the finite-horizon bound (smallest ratio 1.03). W: P 3.2 [1.9,4.6], E 8.3 [6.0,10.5], S 7.5 [4.9,10.4].
By the frozen rule the measured role of information theory is NOT established. No fifth attempt on this idea.

# Verdict, Humanoid-GPT (2026-12-26)
T1 PASS (0.217 [0.166,0.270] and 0.200 [0.152,0.250], but the errors compared are 60 and 79 cm). T1b FAIL (no sequential setting has a rate of 0.1 bit/s or less, so the rule has no target; reported as failed). T2 PASS: 37.89 cm against 61.30 and 74.08, ratio 0.62 [0.51,0.77], better on 17 of 24. T3 FAIL: 1.13 at 0.50 bit/s. T4 PASS. Role of information theory: NOT established. This tracker already reads its position error, and shifting the command helps it little (42 to 34 cm with exact fixes).
