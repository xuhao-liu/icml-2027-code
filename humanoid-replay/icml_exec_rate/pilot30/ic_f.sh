#!/bin/sh
# response-informed Gaussian search on the clips of test C2, with final stage; schedules from design clips (icB, icC)
export RP=16 MB=5 SRC=../lafan_g1_20261227/lafB.npz
sleep 1; while systemctl --user is-active -q xr-ic3; do sleep 5; done
CUDA_VISIBLE_DEVICES=2 FB=.8/.3 ../py2 e2i.py 0 40 1500 icF ../pilot29/rjx.pt ref@icem:4,18,16,1.2,0 ref@icem:4,18,140,.6,0 ref@icem:4,40,16,1.2,0 ref@icem:4,40,140,.6,0 > icF.log 2>&1 &
CUDA_VISIBLE_DEVICES=3 TRK=h FB=.25/0 ../py2 e2i.py 0 40 1500 icFh ../pilot29/rjxh.pt ref@icem:4,18,32,.6,0 ref@icem:4,18,140,.6,0 ref@icem:4,40,32,.6,0 ref@icem:4,40,140,.6,0 > icFh.log 2>&1; wait
