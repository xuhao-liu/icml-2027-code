#!/bin/sh
# measured quadratic cost on the clips of R
export SRC=../lafan_g1_20261227/lafB.npz; C=/data/private/user8/opensource/icml_exec_rate/pilot26
( while [ ! -f H_15.pt ]; do sleep 5; done; CUDA_VISIBLE_DEVICES=2 CH=$C/c5.pt ../py2 specH.py 72 24 1500 400 Q > Q.log 2>&1 ) &
while [ ! -f Hh_15.pt ]; do sleep 5; done; CUDA_VISIBLE_DEVICES=3 TRK=h CH=$C/c5h.pt ../py2 specH.py 72 24 1500 400 Qh > Qh.log 2>&1; wait
