export CUDA_VISIBLE_DEVICES=2; A='ref@30|2|5|4|.2'; P=/data/private/user8/opensource/icml_exec_rate
for s in 1 2 3; do ../py2 fitc.py h $P/pilot22/jdh $P/pilot26/jxh $s 100,400 > fh$s.log 2>&1; ../py2 fitc.py m $P/pilot20/jd $P/pilot26/jx $s 100,400 > fm$s.log 2>&1; done
export RP=16 MB=5 SRC=../lafan_g1_20261227/lafB.npz
for n in 100 400; do for s in 1 2 3; do for t in h m; do o=s$t$n-$s; [ -f $o.done ] && continue; if [ $t = h ]; then export TRK=h FB=.25/0; else unset TRK; export FB=.8/.3; fi; ../py2 e2g.py 0 40 1500 $o k${t}_${n}_$s.pt "$A" > $o.log 2>&1 && touch $o.done; done; done; done
