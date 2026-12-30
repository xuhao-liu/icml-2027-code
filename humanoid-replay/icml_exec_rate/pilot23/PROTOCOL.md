# Frozen test 2: whole commands with a learned response first, sampling second   (written 2026-12-27, before any whole-motion run on these clips)
Data: 60 s list, clips 60-110 (51 clips, all that are left; full 60 s). Never trained on. The first 12 s of clips 60-83 were used in frozen test 1; nothing here was tuned on them. Design used clips 0-23 (and 40-47).
Arms, each followed by the same correction run (8 copies, gain .5), then 8 noisy replays:
- P = 2 joint steps of the learned response (5 damping values, 2 refreshes, blocks of 5 windows, drift weight .2), then 2 elite-mean passes of 16 rollouts at spread .5; about 2780 robot-steps per window.
- cem:4,18 = present search at no smaller budget (2880); cem:8,40 = present search at full budget (12800).
Error = mean world position error of 14 body points (global) and the same without the horizontal pelvis offset (local). Unit of resampling: the clip. Ratios of means, bootstrap 4000.
Rules, trackers separately (HoloMotion: rj2.pt; Humanoid-GPT: rjh.pt, TRK=h):
- C1: local error of P / cem:4,18, one-sided 95% upper bound < 1.
- C2: global error of P / cem:4,18, upper bound < 1 on Humanoid-GPT and < 1.15 on HoloMotion.
- C3: against cem:8,40 with at least 4x fewer robot-steps: global upper bound < 1.25, local < 1.10, falls at most 1 point more.
- C4: search time at least 3x shorter than cem:8,40 on the same card (batches of 4 clips for P, 8192 robots for cem).
Known weakness from design: near-standing clips on HoloMotion, where the joint steps make copies of a run spread apart.
Every rule is reported, passed or not. Files:
c03cff3547731495ca55f81a21326d40f8eef35a3f31fa77c51b6c75b4b70a9f  e2e.py
e2650fa863df2e46ccf1b3133821be70b41316908a439cd06d5946b2d634a0b0  rk.py
e11248bfc348db3bf7a3c8b430f3d508f69a6b54f244deb68952d376b94967c6  rj2.pt
bf6bb7c49f74281084e48841dfc422dfe6231e9d8a7ac7a889e7f60c827af04a  rjh.pt
c119020809c1a0657ae7b92db01695e05ae2802c8bd94e98fcf7863356909d3a  ../pilot20/rj.py
d8e676faf69ab1a8c2128c15d3ab1e396b7c461528d6d8c79b41d898ebc85d47  ../pilot20/jd.py
390656acba8b63b98736d52991c8f4f102797dd42fad849de7ebf0bc881d65f6  ../pilot10/p10.py
caac4f0339b07525ef1860abf5430de18f0b4efb5cdb4fd9a769542df7ba9110  ../pilot7/ttc4.py
