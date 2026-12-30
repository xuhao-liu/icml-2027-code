#!/bin/sh
export MB=5 SRC=../lafan_g1_20261227/lafA.npz RP=8
sleep 1; while systemctl --user is-active -q xr-icf; do sleep 5; done
( CUDA_VISIBLE_DEVICES=2 FB=.8/.3 ../py2 e2i2.py 0 20 1500 icD ../pilot29/rjx.pt cemS:4,18,.3 cemS:4,18,.6 > icD.log 2>&1
  export RP=16 SRC=../lafan_g1_20261227/lafB.npz
  CUDA_VISIBLE_DEVICES=2 FB=.8/.3 ../py2 e2i2.py 0 40 1500 icG ../pilot29/rjx.pt ref@icem:4,8,16,1.2,0 ref@cemS:4,18,.6 ref@icem:1,16,16,1.2,0 ref@icem:8,40,16,1.2,0 ref@cemS:4,40,.6 > icG.log 2>&1 ) &
export TRK=h FB=.25/0 CUDA_VISIBLE_DEVICES=3
../py2 e2i2.py 0 20 1500 icDh ../pilot29/rjxh.pt cemS:4,18,.3 cemS:4,18,.6 > icDh.log 2>&1
export RP=16 SRC=../lafan_g1_20261227/lafB.npz
../py2 e2i2.py 0 40 1500 icGh ../pilot29/rjxh.pt ref@icem:4,8,140,.6,0 ref@cemS:4,18,.6 ref@icem:1,16,140,.6,0 ref@icem:8,40,140,.6,0 ref@cemS:4,40,.6 > icGh.log 2>&1; wait
