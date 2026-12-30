#!/bin/sh
# repeatability of the main editor on the clips of C2: same files, same seed
for i in 1 2; do CUDA_VISIBLE_DEVICES=3 TRK=h RP=16 MB=5 SRC=../lafan_g1_20261227/lafB.npz FB=.25/0 ../py2 e2g.py 0 40 1500 reph$i ../pilot29/rjxh.pt 'ref@30|2|5|4|.2' > reph$i.log 2>&1; done
