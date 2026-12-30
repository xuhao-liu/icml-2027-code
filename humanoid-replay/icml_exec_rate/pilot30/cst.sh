#!/bin/sh
export CUDA_VISIBLE_DEVICES=2 RP=8 MB=5 SRC=../lafan_g1_20261227/lafA.npz
TRK=h FB=.25/0 ../py2 e2r.py 0 20 1500 csth ../pilot29/rjxh.pt ref@cst:4,.2 > csth.log 2>&1
FB=.8/.3 ../py2 e2r.py 0 20 1500 cstm ../pilot29/rjx.pt ref@cst:4,.2 > cstm.log 2>&1
