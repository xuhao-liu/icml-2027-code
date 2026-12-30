# Pilot 18: two objections of a reviewer (fixed 2026-12-26 before any run)
Clips: the 24 clips of 60 s, numbers 36-59, HoloMotion v2.0, commands from pilot17/n_*.pt. Best sequential arm there: S 16.97, E 17.32 cm, P 12.60 cm, no edit 104.
## A. Other physics
The saved commands are replayed, unchanged, with: friction x 0.7; friction x 1.3; torso +2 kg; PD gains x 0.9; PD gains x 1.1; 8 ms extra delay of the motor targets; MuJoCo C instead of MuJoCo Warp.
PASS if in at least 6 of the 7 settings P is at most 0.90 of the better of E and S and at most half of no edit. If P loses to the best sequential arm (ratio above 1) in 3 or more settings, the topic is not feasible in this form.
## B. Sequential search in chunks run side by side
The motion is cut into chunks of 4 s or 2 s that start from the reference pose 1 s (0.6 s) early; every chunk runs seq0 (4 it., 80 samples, position reset); the knots are joined; then the same correction pass. This uses our reset and our correction pass, only the search inside a chunk is sequential.
If P is at most 0.85 of the better chunk arm (upper 95% bound below 1), the simultaneous passes with hand-over are needed for the accuracy. If the ratio is above 0.95, chunks do as well and the contribution is only "reset + side by side + one correction pass". In between: say so. Time is reported next to it.

# Verdict A (2026-12-26): PASS, 6 of 7
World error P / E / S / no edit (cm), ratio of P to the better sequential arm:
friction x 0.7: 12.0 / 16.8 / 18.3 / 103 (0.71); friction x 1.3: 12.5 / 17.3 / 18.0 / 104 (0.72); torso +2 kg: 44.9 / 44.6 / 43.2 / 108 (1.04); gains x 0.9: 30.1 / 39.6 / 43.5 / 126 (0.76); gains x 1.1: 22.9 / 28.8 / 28.7 / 86 (0.80, 0.5% falls for P only); delay 8 ms: 20.7 / 28.5 / 28.1 / 74 (0.74); MuJoCo C: 12.2 / 16.4 / 17.3 / 102 (0.75).
A wrong mass removes the advantage, and wrong gains or delay double or triple everyone's error. The correction would have to be repeated on the real robot or with the identified mass.

# Verdict B (2026-12-26, score_c.py)
Chunks + correction: 4 s chunks 18.05 cm, 2 s chunks 18.68 cm, against P 12.60. See score_c.py for the ratio and interval. Search depth 2520 and 1440 steps against 320.
