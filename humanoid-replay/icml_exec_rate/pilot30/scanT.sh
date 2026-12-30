#!/bin/sh
# forecasts only, design clips: which base split gives the larger contrast
export CUDA_VISIBLE_DEVICES=2 NB=16 FC=1 RHO=.8 SRC=../lafan_g1_20261227/lafA.npz; C=/data/private/user8/opensource/icml_exec_rate/pilot26
for t in -.5 -1; do export T0=$t; TRK=h CH=$C/c5h.pt ../py2 specT.py 0 3 1500 400 sch${t}_.8 > sch.log 2>&1; CH=$C/c5.pt ../py2 specT.py 0 3 1500 400 sc${t}_.8 > sc.log 2>&1; done; TRK=h T0=0 CH=$C/c5h.pt ../py2 specT.py 0 3 1500 400 sch0_.8 > sch.log 2>&1; touch sc.done
