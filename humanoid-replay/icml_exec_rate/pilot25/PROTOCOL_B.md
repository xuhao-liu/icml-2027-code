# Frozen test B: whole 30 s commands, replayed with run-time position feedback   (written before any search on these clips)
Data: HumanTracker benchmark (ht640.npz), the same shuffled list as test A (117 clips of at least 30 s, pitch below 60 degrees, seed 11), numbers 24-71 (48 clips), first 30 s. Numbers 72-116 stay in reserve. Everything below was chosen on 24 design clips of another source.
Command searches (robot-steps per 0.4 s window): none (0); ours = joint steps of the learned response, damping 30e-4, 2 refreshes, block 5, 4 passes, drift weight .2 (620); mean@ours = the same with one response for all windows, their average (620); cem:4,18 = parallel elite-mean search, the best of its budget class on design clips (2,880); cem:8,40 (12,800); seq:4,80,40,20 = sequential receding-horizon search as in TTCO (12,820 needed: 4x80x40 + 20; the counter shows 14,400 because the executing roll is run on all 80 copies).
Judging: 16 replays from the start with 1e-3 noise, the same feedback law for every command: HoloMotion gain .8 with yaw .3; Humanoid-GPT gain .25 without yaw (best for the unedited reference among the values tried). Errors: mean distance of 14 body points in world coordinates (global) and after removing the pelvis offset (local), cm; a fall counts as in the earlier tests.
Primary statistic: geometric mean over clips of the ratio of per-clip errors (Humanoid-GPT has rare very large divergences: the same command scored 19.9 and 25.4 cm in two evaluations), clip bootstrap, 10000 draws, one-sided 95%. Ratios of means are printed beside it, without a rule. Each tracker separately:
- B1 ours / none, both with feedback: global upper < .80 and local upper < 1.
- B2 ours / sequential search: global upper < 1.10 and local upper < 1.20.
- B3 ours / cem:8,40: global upper < 1.25 and local upper < 1.15.
- B4 ours / cem:4,18: global upper < 1 and local upper < 1.
- B5 ours / mean@ours: global upper < 1.
- B6 falls of ours at most 1 point more than the better of cem:8,40 and sequential.
Reported without a rule: all rows without feedback (on design clips sequential search is better than ours there: 34.9 against 45.8 cm geometric on Humanoid-GPT, 20.6 against 30-34 on HoloMotion); the same commands with position measured with 3 cm noise; search time (cards are shared, so timing is repeated separately).
Known weak points on design clips: ours is about 5-10% worse than cem:8,40 and than sequential search in the local error; the serial correction of the earlier test made results worse once feedback is on and is no longer part of the method.
Commands: HoloMotion MB=2 or 4 (clips per batch, results do not depend on it beyond rounding), SRC=ht640.npz, e2z.py 24 48 1500 B|Bh response arms; analysis anB.py. If a run dies for lack of card memory, the remaining arms are run again with the same command under another output name, and nothing else changes.
Written 2026-12-27 05:06 CST. No change after this point:
d74bffdf41d6acb3114d720a82516664a7af915ff9b4a51bea1c4d97dbcf0dce  e2z_frozen.py
955091ffc50a2f67c8719a26c292dd557e06fb7daca4caec982dc70a31221cd4  anB.py
6f0072a0aa0e9ae3bb67915626bbf40e0110ca834bc5d29747586361e5f55413  fbr.py
9d4626a2bbe91a88d1f086b8d6c0b2b3b7060c5d9a49354fa85db71141a82dec  fuse.py
2be39a24135a71d25b34416c44fe982dcbd3362b693b76c585961beceeea3039  dim_src.py
6a4bc59ceb83a221f0dd50b58df4cca126fd6ae896bf728a5f1d537d686ebced  ../pilot8/audit.py
390656acba8b63b98736d52991c8f4f102797dd42fad849de7ebf0bc881d65f6  ../pilot10/p10.py
c119020809c1a0657ae7b92db01695e05ae2802c8bd94e98fcf7863356909d3a  ../pilot20/rj.py
e11248bfc348db3bf7a3c8b430f3d508f69a6b54f244deb68952d376b94967c6  ../pilot20/rj2.pt
bf6bb7c49f74281084e48841dfc422dfe6231e9d8a7ac7a889e7f60c827af04a  ../pilot23/rjh.pt
e2650fa863df2e46ccf1b3133821be70b41316908a439cd06d5946b2d634a0b0  ../pilot23/rk.py
5ea3ffad7f639f81e30d52d4c53383fa4a38ba7ddfb394c5a455a145b7b88c5b  ../pilot11/hg.py
