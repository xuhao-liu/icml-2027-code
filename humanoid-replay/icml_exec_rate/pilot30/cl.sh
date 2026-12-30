#!/bin/sh
# closed form at the scale of the proposal: tests S and T, frozen and recalibrated residual, both trackers
export CUDA_VISIBLE_DEVICES=2 SRC=../lafan_g1_20261227/lafB.npz
C=/data/private/user8/opensource/icml_exec_rate/pilot26
for v in 3 4; do
CH=$C/c5.pt ../py2 refL$v.py 40 16 1500 400 cS$v ../pilot29/S dg a > cS$v.log 2>&1
TRK=h CH=$C/c5h.pt ../py2 refL$v.py 40 16 1500 400 cSh$v ../pilot29/Sh dgh a > cSh$v.log 2>&1
CH=$C/c5.pt ../py2 refT$v.py 56 16 1500 400 cT$v T dg > cT$v.log 2>&1
TRK=h CH=$C/c5h.pt ../py2 refT$v.py 56 16 1500 400 cTh$v Th dgh > cTh$v.log 2>&1
done; touch cl.done
