#!/bin/sh
export SRC=../lafan_g1_20261227/lafB.npz; C=/data/private/user8/opensource/icml_exec_rate/pilot26
CUDA_VISIBLE_DEVICES=2 CH=$C/c5.pt ../py2 specH.py 56 16 1500 400 H > H.log 2>&1 &
CUDA_VISIBLE_DEVICES=3 TRK=h CH=$C/c5h.pt ../py2 specH.py 56 16 1500 400 Hh > Hh.log 2>&1; wait
