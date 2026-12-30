export CUDA_VISIBLE_DEVICES=2 RP=2 SRC=../lafan_g1_20261227/lafA.npz
A="ref@30|2|5|4|.2 ref@cem:4,40 ref@cem:8,40 ref@seq:4,80,40,20"
for i in 1 2; do for m in 1 16; do export MB=$m; FB=.8/.3 ../py2 e2g.py 20 $m 1500 tq_${m}_$i rjx.pt none $A > tq_${m}_$i.log 2>&1; TRK=h FB=.25/0 ../py2 e2g.py 20 $m 1500 tqh_${m}_$i rjxh.pt none $A > tqh_${m}_$i.log 2>&1; done; done
