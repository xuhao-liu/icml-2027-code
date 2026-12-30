#!/bin/sh
# low-budget parallel search with the whole budget in search (no final stage); schedule chosen on design clips lafA 0-19, then one run on the 40 clips of C2. usage: cheap.sh card
export CUDA_VISIBLE_DEVICES=$1 RP=16 MB=5 SRC=../lafan_g1_20261227/lafA.npz
[ -f cdh.done ] || TRK=h FB=.25/0 ../py2 e2g.py 0 20 1500 cdh ../pilot29/rjxh.pt cem:1,24 cem:2,12 cem:3,8 cem:4,6 cem:2,25 cem:3,17 cem:5,10 > cdh.log 2>&1 && touch cdh.done
[ -f cdm.done ] || FB=.8/.3 ../py2 e2g.py 0 20 1500 cdm ../pilot29/rjx.pt cem:1,24 cem:2,12 cem:3,8 cem:4,6 cem:2,25 cem:3,17 cem:5,10 > cdm.log 2>&1 && touch cdm.done
