#!/bin/sh
while [ ! -f tb.done ]; do sleep 5; done
C=/data/private/user8/opensource/icml_exec_rate/pilot26; export CUDA_VISIBLE_DEVICES=3 SRC=../lafan_g1_20261227/lafB.npz
TRK=h CH=$C/c5h.pt ../py2 refT.py 56 16 1500 400 Uh Th dgh > Uh.log 2>&1
