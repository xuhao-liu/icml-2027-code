# Test C2: whole 30 s commands on a third motion source
Written before any rollout of whole commands on lafB.npz.
Data: LAFAN1 on G1, test half (20 of 40 source files), clips 0-39 of the fixed shuffle (clips 40-55 belong to test S). Response nets rjx.pt / rjxh.pt, trained on AMASS-type and HumanTracker motions only.
Design half lafA.npz clips 0-19 was used to choose the final check and to set these rules. What it showed: at the same budget ours is 20-30% better in global error; search with 13,120 steps is better than ours in global error by about 15% (Humanoid-GPT) and 30% (HoloMotion); ILC has about 10% lower local error than ours on HoloMotion.
Ours: 4 joint damped steps of the learned response (30|2|5|4|.2, 620 steps per window), then scale check 1/.6/.3/0 with 2 replays each and 8 model-free iterations on joints, tilt and height (320 steps); 940 in total. Every search gets the same final stage. ILC: 47 replays of the whole motion, gains tuned on 48 ht640 clips (.1/.3/8/8 HoloMotion, .1/.6/8/8 Humanoid-GPT), best iterate kept.
Everybody runs with the same run-time feedback (.8/.3 and .25/0). 16 judge replays.
Statistic: geometric mean over clips of the error ratio; bootstrap over source files, then clips; one-sided 95%.
Rules, each tracker: D1 against feedback alone global upper < .85, local upper < 1. D2 against cem:1,16, cem:4,8, seq:2,16 and ILC global upper < 1; local upper < 1.05 for the three searches. D3 steps the checked parallel search needs to reach our global error (log-linear interpolation between 1,16 / 4,8 / 4,18 / 4,40 / 8,40): lower bound > 3 x ours. D4 falls at most 1 point above the unedited reference. D5 against one response for all windows global upper < 1.
Reported only: ratios to cem:8,40 and seq:4,80, local error against ILC.
No reruns with changed settings, no dropped clips.
