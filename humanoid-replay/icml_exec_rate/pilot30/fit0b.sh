#!/bin/sh
export CUDA_VISIBLE_DEVICES=2 RP=16 MB=5 SRC=../lafan_g1_20261227/lafB.npz FB=.8/.3
for o in 400-1 400-0 100-3; do [ -f m0_$o.log ] && continue; n=${o%-*}; s=${o#*-}; ../py2 e2g.py 0 40 1500 m0_$o km0_${n}_$s.pt 'ref@30|2|5|4|.2' > m0_$o.log 2>&1; done
