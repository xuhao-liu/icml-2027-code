#!/bin/sh
# tuned search (and old editor) on design clips lafA $1..$1+$2, after unit xr-$3 ends; output bs_*
export XDG_RUNTIME_DIR=/run/user/$(id -u) MB=5 SRC=../lafan_g1_20261227/lafA.npz RP=16
F=$1; N=$2; while systemctl --user is-active -q xr-$3 || systemctl --user is-active -q xr-${3}h; do sleep 5; done
A="ref@icem:8,40,140,.6,0 ref@icem:4,40,140,.6,0 ref@icem:4,18,140,.6,0 ref@icem:4,8,140,.6,0"
CUDA_VISIBLE_DEVICES=2 FB=.8/.3 ../py2 ../pilot30/e2i2.py $F $N 1500 bs_$F ../pilot29/rjx.pt $A "ref@30|2|5|4|.2" > bs_$F.log 2>&1 &
CUDA_VISIBLE_DEVICES=3 TRK=h FB=.25/0 ../py2 ../pilot30/e2i2.py $F $N 1500 bs_${F}h ../pilot29/rjxh.pt $A "ref@30|2|5|4|.2" > bs_${F}h.log 2>&1; wait
