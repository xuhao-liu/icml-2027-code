# Pilot 1: does the closed loop make part of the reference motion's bits useless? (fixed 2026-12-25 before any result)
Question. A generator or tokenizer spends bits (tokens, denoising steps) on a reference motion. The robot only executes what the tracker's closed loop passes through. If bits are allocated by the measured closed-loop response instead of by pose error, how many fewer bits give the same executed motion?
System: G1, MuJoCo Warp, frozen HoloMotion v2.0, env.py of rejoin_learn_20261222 (imported, not edited).
Data: AMASS-G1 windows of 6 s. "fit" windows (response and entropy models) come from train.npz, "test" windows from val.npz (subject-disjoint).
Transform: MDCT, 1 s hop, sine window (no block edges), per channel. Channels: 29 joints, root x,y (heading frame of the first frame), z, yaw, pitch, roll. Same transform and same entropy model type for every arm.
Rate: cross-entropy, on test windows, of the quantized integers under per-coefficient distributions fitted on fit windows. Bits per second.
Executed distortion D: RMS over 14 body keypoints and time (first 1 s dropped) of the heading-aligned, root-xy-relative position difference between the motion executed from the coded reference and the motion executed from the original reference.
Arms (only the step sizes differ):
  U   same step for every joint coefficient (joint-angle error); root channels scaled by one tuned factor
  K   steps from the forward-kinematics response: body-point error caused by each channel, no simulation
  KF  K plus a low-pass cut-off, best cut-off chosen on fit windows separately at every rate (strong simple baseline)
  W   steps from the measured closed-loop response per channel and frequency band
Primary number: BD-rate (average log-rate difference at equal D) over the D range covered by all arms with D between 1 cm and 5 cm.
GO: W vs KF <= -15% and W vs U <= -30%, with a window-bootstrap 95% interval below 0 for W vs KF.
STOP this line if W vs KF > -10%. Between: one more tracker must confirm.
Secondary, reported always: completion, excess tracking error to the original reference, linearity check (response at half amplitude), response to a 1e-4 rad perturbation (sensitivity floor).
Addendum 1 (after the first response run with 16 windows, before any rate-distortion result). A 1e-4 rad perturbation already moves the executed motion by about 0.9 cm RMS (a repeat run with identical input: 0.3 cm), and the half-amplitude response ratio is 3.2-3.7 where 1 means linear and 4 means pure floor. So the raw response mostly measures this floor. The W arm now uses floor-subtracted response: (energy at 0.05 rad minus energy at 1e-4 rad) / amplitude^2, 128 windows per cell. Thresholds are unchanged.

Addendum 2 (before any K, KF or W result; the K arm had crashed with NaN). Joints that move none of the 14 body points (ankle and wrist roll) had zero kinematic weight, which gives an infinite step. Their K weight is now floored at a 5 cm lever arm.
