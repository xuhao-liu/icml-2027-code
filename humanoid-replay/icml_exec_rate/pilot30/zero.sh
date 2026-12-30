#!/bin/sh
# control: the joint editor without any information about the error inside windows (projection on 0 directions); only the accumulated offset, the trial runs and the final stage are left
export CUDA_VISIBLE_DEVICES=2 RP=16 MB=5 SRC=../lafan_g1_20261227/lafB.npz
TRK=h FB=.25/0 ../py2 e2j.py 0 40 1500 zoh ../pilot29/rjxh.pt ref@jex:0,4 jex:0,4 > zoh.log 2>&1 &
FB=.8/.3 ../py2 e2j.py 0 40 1500 zom ../pilot29/rjx.pt ref@jex:0,4 jex:0,4 > zom.log 2>&1; wait
