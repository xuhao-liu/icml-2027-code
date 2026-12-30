# Pilot 11: second tracker, Humanoid-GPT (fixed 2026-12-26 before its first optimization run)
Port check: same observations as the original code except the gyro (one 1 ms substep stale there), joint difference 0.002-0.007 rad rms over 12 s on three clips, same position errors.
A prediction of mine failed before the run: Humanoid-GPT is given its position error as an input, so I expected it to forget a position error. It does not: 93-101% of a 10 cm start offset is left after 10 s (HoloMotion v2.0: 99-104%). So both trackers need the closing pass, and the contrast I wanted (a tracker that needs none) is not available here.
Test, no tuning: settings frozen from HoloMotion v2.0 (p 8, N 40, H 40, E 20, bake gain 0.5), clips 16-47 of the shuffled train list, references smoothed as in the release. Arms: bake alone; par raw and + bake; seq (4,80,40,20) raw and + bake; seq0 (1,80,40,20) + bake.
PASS: par + bake at most 1.10 times the best sequential arm, at least 25% below bake alone, no more falls.

## Result 2026-12-26 (Humanoid-GPT, 32 clips)
no edit 47.86; bake alone 32.68; par raw 27.15; par + bake 21.11 (0.4% falls, one run of 256); seq0 (1 it.) + bake 28.31 (0.4%); seq (4 it.) 25.81 (0%); + bake 30.49 (0.8%).
par + bake over seq (4 it.): 0.82 [0.63,1.04], better on 15 of 32 clips; over bake alone 0.65 [0.55,0.74]. The two error conditions pass. "No more falls" fails strictly, by one run in 256 against the best sequential arm. Medians: par + bake 12.24, seq 13.21, seq + bake 12.11.
