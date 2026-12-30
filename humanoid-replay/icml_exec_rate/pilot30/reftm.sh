#!/bin/sh
while [ ! -f T_15.pt ]; do sleep 5; done; sleep 5
C=/data/private/user8/opensource/icml_exec_rate/pilot26; export CUDA_VISIBLE_DEVICES=3 SRC=../lafan_g1_20261227/lafB.npz
CH=$C/c5.pt ../py2 refT.py 56 16 1500 400 Um T dg > Um.log 2>&1
