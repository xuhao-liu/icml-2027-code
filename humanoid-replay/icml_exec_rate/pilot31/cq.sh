#!/bin/sh
export SRC=../lafan_g1_20261227/lafA.npz CUDA_VISIBLE_DEVICES=3
for h in "" h; do TRK=$h CPU=8 ../py2 cputest.py 2 3 400; TRK=$h ../py2 cputest.py 2 3 400; done
