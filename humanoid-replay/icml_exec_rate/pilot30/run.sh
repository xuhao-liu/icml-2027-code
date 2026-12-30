#!/bin/sh
# usage: run.sh card tracker(h|m)   whole commands on the 40 LAFAN1 clips of test C2 (already used, so descriptive only)
export CUDA_VISIBLE_DEVICES=$1 RP=16 MB=5 SRC=../lafan_g1_20261227/lafB.npz
if [ $2 = h ]; then export TRK=h FB=.25/0; N=rjxh.pt; else export FB=.8/.3; N=rjx.pt; fi
go(){ o=$1; r=$2; shift 2; [ -f $o.done ] && return; ../py2 e2g.py 0 40 1500 $o $r "$@" > $o.log 2>&1 && grep -q JOB_OK $o.log && touch $o.done; }
A='30|2|5|4|.2'
go k$2_400 k$2_400_0.pt "ref@$A"
go raw$2 ../pilot29/$N "$A" cem:4,40 cem:8,40
go k$2_100 k$2_100_0.pt "ref@$A"
go k$2_1600 k$2_1600_0.pt "ref@$A"
go n$2_25600 rj$2_25600_0.pt "ref@$A"
go raws$2 ../pilot29/$N seq:4,80,40,20
go k$2_20 k$2_20_0.pt "ref@$A"
go n$2_6400 rj$2_6400_0.pt "ref@$A"
