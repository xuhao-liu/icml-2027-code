#!/bin/sh
# batch-size timing on a quiet card: my two other units on card 3 are paused meanwhile and resumed at the end
export XDG_RUNTIME_DIR=/run/user/$(id -u); U="xr-after.service xr-seeds3.service"
res() { for u in $U; do systemctl --user kill --signal=CONT $u; done; }; trap res EXIT INT TERM
for u in $U; do systemctl --user kill --signal=STOP $u; done; sleep 3
A='ref@30|2|5|4|.2'
( export CUDA_VISIBLE_DEVICES=3 SRC=../lafan_g1_20261227/lafA.npz RP=2 MB=16
for n in 1 4 8; do TILE=$n FB=.8/.3 ../py2 e2t.py 20 48 1500 bm$n ../pilot29/rjx.pt "$A" > bm$n.log 2>&1; TRK=h TILE=$n FB=.25/0 ../py2 e2t.py 20 48 1500 bh$n ../pilot29/rjxh.pt "$A" > bh$n.log 2>&1; done )
touch tb.done; res
C=/data/private/user8/opensource/icml_exec_rate/pilot26; export CUDA_VISIBLE_DEVICES=3 NB=16 SRC=../lafan_g1_20261227/lafB.npz
for q in i a; do CH=$C/c5.pt ../py2 refL2.py 40 16 1500 400 Mm$q ../pilot29/S dg $q > Mm$q.log 2>&1; TRK=h CH=$C/c5h.pt ../py2 refL2.py 40 16 1500 400 Mh$q ../pilot29/Sh dgh $q > Mh$q.log 2>&1; done
