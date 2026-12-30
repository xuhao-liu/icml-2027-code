#!/bin/sh
export RP=8 MB=5 SRC=../lafan_g1_20261227/lafA.npz
sleep 1; while systemctl --user is-active -q xr-ic2; do sleep 5; done
L="icem:4,18,8,.6,0 icem:4,18,8,1.2,0 icem:4,18,16,.6,0 icem:4,18,16,1.2,0 icem:4,18,32,1.2,0 icem:4,18,64,1.2,0"
CUDA_VISIBLE_DEVICES=2 FB=.8/.3 ../py2 e2i.py 0 20 1500 icC ../pilot29/rjx.pt $L > icC.log 2>&1 &
CUDA_VISIBLE_DEVICES=3 TRK=h FB=.25/0 ../py2 e2i.py 0 20 1500 icCh ../pilot29/rjxh.pt $L > icCh.log 2>&1; wait
