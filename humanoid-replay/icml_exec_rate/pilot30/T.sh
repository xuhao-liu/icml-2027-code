#!/bin/sh
export CUDA_VISIBLE_DEVICES=2 SRC=../lafan_g1_20261227/lafB.npz; C=/data/private/user8/opensource/icml_exec_rate/pilot26
CH=$C/c5.pt ../py2 specT.py 56 16 1500 400 T >> T.log 2>&1 &
TRK=h CH=$C/c5h.pt ../py2 specT.py 56 16 1500 400 Th >> Th.log 2>&1; wait
