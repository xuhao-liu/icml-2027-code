#!/bin/sh
export CUDA_VISIBLE_DEVICES=3 RP=16 MB=5 SRC=../lafan_g1_20261227/lafB.npz FB=.8/.3
../py2 e2j.py 0 40 1500 jm ../pilot29/rjx.pt ref@jfd:4,4 ref@jex:4,4 ref@jfd:4,2 ref@jfd:8,4 > jm.log 2>&1 && touch jm.done
