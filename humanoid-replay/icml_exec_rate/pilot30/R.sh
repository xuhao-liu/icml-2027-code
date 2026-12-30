#!/bin/sh
export SRC=../lafan_g1_20261227/lafB.npz; C=/data/private/user8/opensource/icml_exec_rate/pilot26
CUDA_VISIBLE_DEVICES=2 CAL=0.559 CH=$C/c5.pt ../py2 specR.py 72 24 1500 400 R >> R.log 2>&1 &
CUDA_VISIBLE_DEVICES=3 CAL=0.340 TRK=h CH=$C/c5h.pt ../py2 specR.py 72 24 1500 400 Rh >> Rh.log 2>&1; wait
