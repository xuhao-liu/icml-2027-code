#!/bin/sh
# the other cells of trajectory/scores x joint/per window, and the joint solve without the offset term
export CUDA_VISIBLE_DEVICES=${1:-3} RP=16 MB=5 SRC=../lafan_g1_20261227/lafB.npz
[ -f kh.done ] || TRK=h FB=.25/0 ../py2 e2k.py 0 40 1500 kh ../pilot29/rjxh.pt ref@trj:4 'ref@30|2|5|4|0' trj:4 > kh.log 2>&1 && touch kh.done
[ -f km.done ] || FB=.8/.3 ../py2 e2k.py 0 40 1500 km ../pilot29/rjx.pt ref@trj:4 'ref@30|2|5|4|0' trj:4 > km.log 2>&1 && touch km.done
