# Frozen test A: value of one error trajectory in bits, forecast before any edited rollout   (written 2026-12-27 03:37 CST, before any run on these clips)
Data: another source, HumanTracker benchmark (ht640.npz), clips of at least 30 s with torso pitch below 60 degrees (117, shuffled with seed 11), numbers 0-15, first 12 s, 30 windows of 0.4 s each. No near copies in the training motions (dd.log: median joint distance to the closest training window at least .109 rad). Never used with the learned response. Windows with start cost >= 0.1 m^2 left out (known before search).
Search and step share the same k directions (top eigenvectors of the learned response, k = 1,2,4,8,16,32), two proposal spreads (1 and 2 times the scale of the theorem), three dampings of the step: 36 cells. Value in bits = log2 of the number of scored draws whose expected best cost equals the cost of one damped step computed from ONE measured error trajectory. Measured with 1024 draws (2048 for k >= 16); cells whose measured value lies outside the range are left out.
Forecasts (search curve, step cost) are written to disk before the first edited rollout of a clip. Channel files c4.pt / c4h.pt and ONE number per tracker (extra mismatch of steps, fitted on 6 design clips): HoloMotion 4.70, Humanoid-GPT 1.48. One-constant laws fitted on the same design clips: fixed dimension min(k,k0)/2 log2(1/eta) k0 = 16.07 / 17.45; share of k 1.98 / 1.76; c log2(1+k) log2(1/eta) c = 2.29 / 2.15, all with the same forecast eta.
Unit of resampling: the clip, 2000 draws. Rules, each tracker separately:
- A1: mean |forecast - measured| <= 1 doubling over the usable cells.
- A2: correlation >= 0.90.
- A3: channel error / error of the best one-constant law, one-sided 95% upper bound <= 0.80.
- A4: measured value grows from k=2 to k=16 (spread 1, damping 3e-4) by more than 2 bits, one-sided 95%.
- A5: score-only regression that knows the response (ridge chosen in hindsight) with 128 scored rollouts stays above the one step (damping 3e-4) at k = 4,8,16,32, one-sided 95% each.
Reported without a rule: closed form of the theorem; per-clip errors against a table of design means (on design clips the table was as good or better per clip: 0.70 against 0.80 and 0.65 against 0.93).
Every rule is reported, passed or not. No change after this point:
1b3b3a67f683d1657b223b05a49dd44a9fb4137ad359183cd97bd615a80bdeb1  dimf.py
8d7e33204a19c3acdbb4f27b31b8e25c98c6a5b60a6f87af3f3804a14a111272  anA.py
4049317111e5bff531fc936a59d94aecd00fc5b1c479a369aec2e6ce762d00d0  c4.pt
c056bfbf33e95b370da29b6449098041174d2eb588cd27caef3fea85e63119ec  c4h.pt
2bff812d54fbccf6dd3d2bcdbd277ed9ac9af16199948666ac0b013ba290224a  ../pilot22/chan3.py
e3597dcfad67c88fa41d73c9ed70c7f5b20de1856558bd34c8fc02881bfcf3ec  ../pilot22/riv.py
c119020809c1a0657ae7b92db01695e05ae2802c8bd94e98fcf7863356909d3a  ../pilot20/rj.py
f6711c893b147fbddd59c052b1dff78c3485865a771c6dcd22c13ca27c466baf  ../pilot20/gn.py
bafbfe999f8a8b962d1af9dc2837b383ab283f51cb223553f6ca8ea13368c532  ../pilot20/gd.py
