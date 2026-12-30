#!/bin/sh
export RP=16 MB=5 SRC=../lafan_g1_20261227/lafB.npz
sleep 1; while systemctl --user is-active -q xr-icf; do sleep 5; done
CUDA_VISIBLE_DEVICES=2 FB=.8/.3 ../py2 e2i.py 0 40 1500 icG ../pilot29/rjx.pt ref@icem:4,8,16,1.2,0 ref@icem:8,40,16,1.2,0 ref@icem:4,8,140,.6,0 ref@icem:8,40,140,.6,0 > icG.log 2>&1 &
CUDA_VISIBLE_DEVICES=3 TRK=h FB=.25/0 ../py2 e2i.py 0 40 1500 icGh ../pilot29/rjxh.pt ref@icem:4,8,140,.6,0 ref@icem:8,40,140,.6,0 ref@icem:4,8,32,.6,0 ref@icem:8,40,32,.6,0 > icGh.log 2>&1; wait
