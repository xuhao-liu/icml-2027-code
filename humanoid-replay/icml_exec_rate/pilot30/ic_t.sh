#!/bin/sh
export RP=8 MB=5 SRC=../lafan_g1_20261227/lafA.npz
sleep 1; while systemctl --user is-active -q xr-hs; do sleep 10; done
CUDA_VISIBLE_DEVICES=2 FB=.8/.3 ../py2 e2i.py 0 20 1500 icA ../pilot29/rjx.pt ref@icem:4,18,8,.3,0 ref@icem:4,18,8,.6,0 ref@icem:4,18,8,1.2,0 ref@icem:4,18,16,.3,0 ref@icem:4,18,16,.6,0 ref@icem:4,18,32,.3,0 ref@icem:4,18,32,.6,0 ref@cem:4,18 > icA.log 2>&1 &
CUDA_VISIBLE_DEVICES=3 TRK=h FB=.25/0 ../py2 e2i.py 0 20 1500 icAh ../pilot29/rjxh.pt ref@icem:4,18,8,.3,0 ref@icem:4,18,8,.6,0 ref@icem:4,18,8,1.2,0 ref@icem:4,18,16,.3,0 ref@icem:4,18,16,.6,0 ref@icem:4,18,32,.3,0 ref@icem:4,18,32,.6,0 ref@cem:4,18 > icAh.log 2>&1; wait
