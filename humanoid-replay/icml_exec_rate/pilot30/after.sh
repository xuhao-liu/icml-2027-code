#!/bin/sh
# waits for the timing runs, stops the rest of chk.sh (done by seeds.sh on the other card); then batch-size timing on the quiet card, the 2x2 cells and the diagnosis without the stale covariance
export XDG_RUNTIME_DIR=/run/user/$(id -u); while [ ! -f th.done ]; do systemctl --user is-active -q xr-chk || break; sleep 5; done; systemctl --user stop xr-chk
L=../lafan_g1_20261227/lafA.npz; C=/data/private/user8/opensource/icml_exec_rate/pilot26; export CUDA_VISIBLE_DEVICES=3 SRC=$L; A='ref@30|2|5|4|.2'
for n in 1 4 8; do RP=2 MB=48 TILE=$n FB=.8/.3 ../py2 e2t.py 20 48 1500 bm$n ../pilot29/rjx.pt "$A" > bm$n.log 2>&1; TRK=h RP=2 MB=48 TILE=$n FB=.25/0 ../py2 e2t.py 20 48 1500 bh$n ../pilot29/rjxh.pt "$A" > bh$n.log 2>&1; done; touch b.done
sh ./two.sh 3 &
D="0 8 1500 400"
TRK=h CH=$C/c5h.pt ../py2 diag2.py $D d2gh > d2gh.log 2>&1; CH=$C/c5.pt ../py2 diag2.py $D d2g > d2g.log 2>&1; wait
