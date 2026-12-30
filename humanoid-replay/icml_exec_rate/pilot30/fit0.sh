#!/bin/sh
# HoloMotion, 100 and 400 windows, only groups around the unedited command
export CUDA_VISIBLE_DEVICES=3; P=/data/private/user8/opensource/icml_exec_rate; A='ref@30|2|5|4|.2'
for s in 0 1 2 3; do ../py2 fitc0.py m0 $P/pilot20/jd $P/pilot26/jx $s 100,400 > fm0$s.log 2>&1; done
export RP=16 MB=5 SRC=../lafan_g1_20261227/lafB.npz FB=.8/.3
for s in 0 1 2 3; do [ -f m0_100-$s.log ] && continue; ../py2 e2g.py 0 40 1500 m0_100-$s km0_100_$s.pt "$A" > m0_100-$s.log 2>&1; done
for s in 0 1; do ../py2 e2g.py 0 40 1500 m0_400-$s km0_400_$s.pt "$A" > m0_400-$s.log 2>&1; done
