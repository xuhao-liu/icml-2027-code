#!/bin/sh
export RP=8 MB=5 SRC=../lafan_g1_20261227/lafA.npz
L="icem:4,18,8,.15,0 icem:4,18,8,.3,0 icem:4,18,16,.15,0 icem:4,18,16,.3,0 icem:4,18,32,.15,0 icem:4,18,32,.3,0 icem:4,18,32,.6,0 icem:4,18,64,.3,0 icem:4,18,64,.6,0 icem:4,18,140,.6,0 icem:4,18,140,.3,.5 icem:4,18,140,.15,1 cem:4,18"
CUDA_VISIBLE_DEVICES=2 FB=.8/.3 ../py2 e2i.py 0 20 1500 icB ../pilot29/rjx.pt $L > icB.log 2>&1 &
CUDA_VISIBLE_DEVICES=3 TRK=h FB=.25/0 ../py2 e2i.py 0 20 1500 icBh ../pilot29/rjxh.pt $L > icBh.log 2>&1; wait
