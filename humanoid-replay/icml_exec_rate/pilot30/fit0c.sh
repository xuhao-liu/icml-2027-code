#!/bin/sh
export CUDA_VISIBLE_DEVICES=3; P=/data/private/user8/opensource/icml_exec_rate; while [ ! -f m0_100-3.json ]; do sleep 5; done
../py2 fitc0.py m0 $P/pilot20/jd $P/pilot26/jx 0 1600 > fm00b.log 2>&1
export RP=16 MB=5 SRC=../lafan_g1_20261227/lafB.npz FB=.8/.3
for o in 400-2 400-3 1600-0; do [ -f m0_$o.log ] && continue; n=${o%-*}; s=${o#*-}; ../py2 e2g.py 0 40 1500 m0_$o km0_${n}_$s.pt 'ref@30|2|5|4|.2' > m0_$o.log 2>&1; done
