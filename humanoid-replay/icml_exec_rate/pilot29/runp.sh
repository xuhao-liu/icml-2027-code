export CUDA_VISIBLE_DEVICES=2 RP=8 MB=5 SRC=../lafan_g1_20261227/lafA.npz
FB=.8/.3 ../py2 e2g.py 0 20 1500 pn rjx.pt 'ref@P:30|2|5|4|.2|1|40|.5' 'ref@P:30|2|5|4|.2|2|40|.5' 'ref@P:30|2|5|4|.2|2|40|.3' ref@cem:4,18 ref@cem:4,40 > pn.log 2>&1
export TRK=h; FB=.25/0 ../py2 e2g.py 0 20 1500 ph rjxh.pt 'ref@P:30|2|5|4|.2|1|40|.5' 'ref@P:30|2|5|4|.2|2|40|.5' 'ref@P:30|2|5|4|.2|2|40|.3' ref@cem:4,18 ref@cem:4,40 > ph.log 2>&1
