#!/bin/sh
export SRC=../lafan_g1_20261227/lafB.npz; C=/data/private/user8/opensource/icml_exec_rate/pilot26
CUDA_VISIBLE_DEVICES=2 REF=../pilot29/S CH=$C/c5.pt ../py2 specHS.py 40 16 1500 400 HS > HS.log 2>&1 &
CUDA_VISIBLE_DEVICES=3 REF=../pilot29/Sh TRK=h CH=$C/c5h.pt ../py2 specHS.py 40 16 1500 400 HSh > HSh.log 2>&1; wait
