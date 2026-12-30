#!/bin/sh
# design clips only: does the alignment experiment work, two clips per tracker
export CUDA_VISIBLE_DEVICES=2 SRC=../lafan_g1_20261227/lafA.npz; C=/data/private/user8/opensource/icml_exec_rate/pilot26
CH=$C/c5.pt ../py2 specT.py 6 2 1500 400 dT > dT.log 2>&1 &
TRK=h CH=$C/c5h.pt ../py2 specT.py 6 2 1500 400 dTh > dTh.log 2>&1; wait
