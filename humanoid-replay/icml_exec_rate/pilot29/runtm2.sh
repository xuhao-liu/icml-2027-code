export CUDA_VISIBLE_DEVICES=2 RP=2 SRC=../lafan_g1_20261227/lafA.npz MB=16
FB=.8/.3 ../py2 e2g.py 20 48 1500 tb rjx.pt none 'ref@30|2|5|4|.2' ref@cem:4,40 > tb.log 2>&1
TRK=h FB=.25/0 ../py2 e2g.py 20 48 1500 tbh rjxh.pt none 'ref@30|2|5|4|.2' ref@cem:4,40 > tbh.log 2>&1
