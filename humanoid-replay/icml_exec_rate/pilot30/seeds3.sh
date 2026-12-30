#!/bin/sh
# helps seeds.sh from the other end once the timing runs are over
while [ ! -f b.done ]; do sleep 10; done
export CUDA_VISIBLE_DEVICES=3 RP=16 MB=5 SRC=../lafan_g1_20261227/lafB.npz; A='ref@30|2|5|4|.2'
for o in sm400-3 sh400-3 sm400-2 sh400-2 sm400-1 sh400-1; do [ -f $o.done ] || [ -f $o.log ] && continue; s=${o#*-}; t=$(echo $o | cut -c2); if [ $t = h ]; then export TRK=h FB=.25/0; else unset TRK; export FB=.8/.3; fi; ../py2 e2g.py 0 40 1500 $o k${t}_400_$s.pt "$A" > $o.log 2>&1 && touch $o.done; done
