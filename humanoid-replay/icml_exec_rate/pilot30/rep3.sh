#!/bin/sh
export CUDA_VISIBLE_DEVICES=2 RP=16 MB=5 SRC=../lafan_g1_20261227/lafB.npz A='ref@30|2|5|4|.2'
FB=.8/.3 ../py2 e2g.py 0 40 1500 repm3 ../pilot29/rjx.pt "$A" > repm3.log 2>&1 &
TRK=h FB=.25/0 ../py2 e2g.py 0 40 1500 reph3 ../pilot29/rjxh.pt "$A" > reph3.log 2>&1; wait
