#!/bin/sh
export MB=5 RP=16 SRC=../lafan_g1_20261227/lafB.npz CUDA_VISIBLE_DEVICES=2 FB=.8/.3
../py2 e2i2.py 0 40 1500 icG ../pilot29/rjx.pt ref@icem:4,8,140,.6,0 ref@cemS:4,18,.6 ref@icem:8,40,140,.6,0 ref@icem:1,16,140,.6,0 ref@cemS:4,40,.6 ref@icem:4,8,16,1.2,0 > icG.log 2>&1
