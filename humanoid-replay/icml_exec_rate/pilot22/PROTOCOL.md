# Frozen test 1: does the learned command channel forecast search before it is run?   (written 2026-12-26, before any run on these clips)
Data: 60 s list, clips 60-83 (never used, never trained on), first 12 s (600 frames, 30 windows of 0.4 s each), unedited command, K = 512 edited rollouts per window and shape. Both trackers.
Shapes: usual (spread 1), half (0.5), matched (learned covariance of the damped correction, scaled by the window's error), legs (1.5, legs only), constant (same edit on all four knots). legs and constant were never looked at in design; constant is of a kind (correlated knots) absent from all offline data.
Channel and rivals: c4.pt (HoloMotion), c4h.pt (Humanoid-GPT), fitted on training motions only. Rivals fitted on the same windows: free = same channel without context; two = lognormal moments; curve = best-of-N curve; two and curve are told context, start cost and the power of the edit in each of the 12 groups.
Forecast files are written before the first edited rollout of a clip. Windows with start cost >= 0.1 m^2 are left out (known before search). Unit of resampling: the clip, 4000 draws.
Rules, each tracker separately:
- A1: forecast / measured mean cost of best-of-N within [0.85, 1.15] in all 50 cells (5 shapes x N = 1..512).
- A2: mean |log ratio| over the 50 cells <= 0.08.
- A3: single-clip mean |log error| on the two correlated shapes (matched, constant): channel better than each of the three rivals, 95% interval of the gain above 0. All-shape gain is reported as well.
- B: one step from the measured error (damping 1e-4, 1 rollout to measure) has lower mean cost than best of 128 draws of usual, half and matched, one-sided 95%.
- D: budget in bits from the closed form (p_refined, -log2 of the chance that a draw reaches 90/75/60/45/30% of the start cost): mean error <= 1 doubling over cells with at most 8 measured bits.
Every rule and every rival is reported, passed or not. No change of code or models after this point:
d0fb3a9e9dd60b4b24b46f333024645e9a3312ae795e210a6bc928058ecc488c  fz3.py
fa78bdf5001cde957bbede78852dfd05bdaa6d1a03820d233cba1457318a6dff  an3.py
2bff812d54fbccf6dd3d2bcdbd277ed9ac9af16199948666ac0b013ba290224a  chan3.py
e3597dcfad67c88fa41d73c9ed70c7f5b20de1856558bd34c8fc02881bfcf3ec  riv.py
4049317111e5bff531fc936a59d94aecd00fc5b1c479a369aec2e6ce762d00d0  c4.pt
c056bfbf33e95b370da29b6449098041174d2eb588cd27caef3fea85e63119ec  c4h.pt
01926490459c236647ee58c890760b45cbdd1286e5da4fc9bf811a22de44827c  mm.pt
279642caeb3f87a1dad4295efb9e3a5ae26ef01bdfc976a0bd5cd7e4e8eada3c  mh.pt
c119020809c1a0657ae7b92db01695e05ae2802c8bd94e98fcf7863356909d3a  ../pilot20/rj.py
f6711c893b147fbddd59c052b1dff78c3485865a771c6dcd22c13ca27c466baf  ../pilot20/gn.py
d30e5dd003245399ec5d76ea9de08be9acb31c7d108e57d3b4f1366f1763e7d3  ../pilot20/cov.py
bafbfe999f8a8b962d1af9dc2837b383ab283f51cb223553f6ca8ea13368c532  ../pilot20/gd.py
