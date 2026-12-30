#!/bin/sh
# two last checks. 1: batch wall-clock, 48 design clips, three interleaved repeats, search at the budgets that gave our error on C2 (with final stage 5,38 / 4,32; without 6,40 / 4,35). 2: constant matrices from three other random draws of the training windows, whole commands on the clips of C2.
export CUDA_VISIBLE_DEVICES=3; A='ref@30|2|5|4|.2'; P=/data/private/user8/opensource/icml_exec_rate
export RP=2 MB=16 SRC=../lafan_g1_20261227/lafA.npz
[ -f tm.done ] || FB=.8/.3 ../py2 e2g.py 20 48 1500 tm ../pilot29/rjx.pt "$A" ref@cem:5,38 cem:6,40 "$A" ref@cem:5,38 cem:6,40 "$A" ref@cem:5,38 cem:6,40 > tm.log 2>&1 && touch tm.done
[ -f th.done ] || TRK=h FB=.25/0 ../py2 e2g.py 20 48 1500 th ../pilot29/rjxh.pt "$A" ref@cem:4,32 cem:4,35 "$A" ref@cem:4,32 cem:4,35 "$A" ref@cem:4,32 cem:4,35 > th.log 2>&1 && touch th.done
for s in 1 2 3; do ../py2 fitc.py h $P/pilot22/jdh $P/pilot26/jxh $s 100,400 > fh$s.log 2>&1; ../py2 fitc.py m $P/pilot20/jd $P/pilot26/jx $s 100,400 > fm$s.log 2>&1; done
export RP=16 MB=5 SRC=../lafan_g1_20261227/lafB.npz
for n in 100 400; do for s in 1 2 3; do for t in h m; do o=s$t$n-$s; [ -f $o.done ] && continue; if [ $t = h ]; then export TRK=h FB=.25/0; else unset TRK; export FB=.8/.3; fi; ../py2 e2g.py 0 40 1500 $o k${t}_${n}_$s.pt "$A" > $o.log 2>&1 && touch $o.done; done; done; done
