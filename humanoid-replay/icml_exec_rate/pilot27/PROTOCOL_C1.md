# Frozen test C1: whole 30 s commands on the reserve clips   (written before any run on these clips)
Data: HumanTracker benchmark (ht640.npz), shuffled list of 117 long clips (seed 11), numbers 72-116 (45 clips), first 30 s. Never run before. Test B (numbers 24-71) had failed most of its rules; it became design data. What was changed because of it:
1. the response networks were trained again on both motion sources: the old data plus 474 pieces of 8 s from 417 benchmark clips that are not among numbers 24-116 and are no near copies of them (split.py: at most 5% of their 1 s windows closer than .08 rad and median distance above .10 rad to any evaluation clip). The old HoloMotion network explained a share of -2.23 of the error change on the new source, the new one .40. So this is a test on new clips of a source that is in the training set, not a test on an unseen source.
2. a replay check at the end of every search, also given to every rival: the edit is scaled by 1, .6, .3 or 0, four replays each with feedback and seeds that differ from the judge; every clip keeps the scaling with the lowest global error + 3 x local error + 500 cm x fall share. Cost 320 robot-steps per window, included in the count.
Searches (robot-steps per 0.4 s window with the check): none (0); ours = joint steps of the learned response, damping 30e-4, 2 refreshes, block 5, 4 passes, drift weight .2 (940); mean@ours = the same with one response for all windows (940); cem:4,18 parallel elite-mean search (3,200); cem:8,40 (13,120); seq:4,80,40,20 = sequential receding-horizon search as in TTCO (13,140 needed, counter 14,720). Reported without a rule: ours with 2 passes and the cheap check 1/.5 with 2 replays (460), every command before the check, every command without feedback.
Judge: 16 replays from the start with 1e-3 noise, feedback HoloMotion .8 with yaw .3, Humanoid-GPT .25 without yaw, the same for every command. Statistic: geometric mean over clips of the ratio of per-clip errors, clip bootstrap with 10000 draws, one-sided 95%. Each tracker separately:
- C1 ours / none, both with feedback: global upper < .80, local upper < 1.
- C2 ours / TTCO: global and local upper < 1.15 (design values 0.97 and 1.07 on Humanoid-GPT, 1.05 and 1.05 on HoloMotion).
- C3 ours / cem:8,40: global and local upper < 1.15 (design 1.01, 1.01; 1.02, 1.01).
- C4 ours / cem:4,18: global and local upper < 1.
- C5 falls at most 1 point above the unedited reference with feedback. (On HoloMotion four design clips fall for the unedited reference and for ours alike; the large searches rescue one of them. Falls of all rows are reported.)
- C6 ours / mean@ours: global upper < 1.
Commands: SRC=ht640.npz RAW=1 CF=1,.6,.3,0 CR=4 MB=3 FB=0/0,<feedback> e2c.py 72 45 1500 C|Ch rjx.pt|rjxh.pt none 'chk@30|2|5|4|.2' 'chk@mean@30|2|5|4|.2' chk@cem:4,18 chk@seq:4,80,40,20 chk@cem:8,40; then CF=1,.5 CR=2 for 'chk@30|2|5|2|.2' (name Cf|Cfh). Analysis anC.py. If a run dies for lack of card memory, the missing arms are run again with the same command under another output name.
Written 2026-12-27 08:21 CST. No change after this point:
37dc8c23d8c7c2228ea46d806f315ce5b8d81322b94d5829a2da4860b1ba6d92  e2c.py
8146bca1c6688939b391730e2742e27437c700c4cc170252e6341a27561e57c6  anC.py
2ca170744000eaa8061df2a6b15bbc543f26054ddc2c54e3387a7b5e515f3527  sl.py
6f0072a0aa0e9ae3bb67915626bbf40e0110ca834bc5d29747586361e5f55413  fbr.py
9d4626a2bbe91a88d1f086b8d6c0b2b3b7060c5d9a49354fa85db71141a82dec  fuse.py
2be39a24135a71d25b34416c44fe982dcbd3362b693b76c585961beceeea3039  dim_src.py
3f274f3b3e4e22994e34ce2155b399dcbe211ecc642c5d1fc57bd39f80190255  split.py
b7a458ad5bf879d1a945474229e169e5b01ef8b0f712214d753473b9df936493  train_idx.npy
4a7aa08c6ae50a5488a58bccd8f2ecceb54c76e30b6da4077b54445e11e1b12d  rjx.pt
036b47d8f023dfc4eaf7b52255ab3b52b0240eabea08e5d7bdcb6de5cf1d2fd9  rjxh.pt
6a4bc59ceb83a221f0dd50b58df4cca126fd6ae896bf728a5f1d537d686ebced  ../pilot8/audit.py
390656acba8b63b98736d52991c8f4f102797dd42fad849de7ebf0bc881d65f6  ../pilot10/p10.py
c119020809c1a0657ae7b92db01695e05ae2802c8bd94e98fcf7863356909d3a  ../pilot20/rj.py
5ea3ffad7f639f81e30d52d4c53383fa4a38ba7ddfb394c5a455a145b7b88c5b  ../pilot11/hg.py
