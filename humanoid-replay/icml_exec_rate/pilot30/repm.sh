#!/bin/sh
for i in 1 2; do CUDA_VISIBLE_DEVICES=3 RP=16 MB=5 SRC=../lafan_g1_20261227/lafB.npz FB=.8/.3 ../py2 e2g.py 0 40 1500 repm$i ../pilot29/rjx.pt 'ref@30|2|5|4|.2' > repm$i.log 2>&1; done
