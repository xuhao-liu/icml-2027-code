#!/bin/sh
# final stage of C1 (scale choice only, four replays per scale, 940 steps in total) on the clips of C2
while systemctl --user is-active --quiet xr-cst.service || systemctl --user is-active --quiet xr-fit0b.service; do sleep 5; done
export CUDA_VISIBLE_DEVICES=2 RP=16 MB=5 CR=4 SRC=../lafan_g1_20261227/lafB.npz
TRK=h FB=.25/0 ../py2 e2g.py 0 40 1500 ckh ../pilot29/rjxh.pt 'chk@30|2|5|4|.2' > ckh.log 2>&1
FB=.8/.3 ../py2 e2g.py 0 40 1500 ckm ../pilot29/rjx.pt 'chk@30|2|5|4|.2' > ckm.log 2>&1
