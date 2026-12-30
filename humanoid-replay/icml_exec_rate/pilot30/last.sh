#!/bin/sh
# last two comparisons on the 40 clips of C2, one run each: low-budget search without final stage (schedule from cdh/cdm), informed score-only rival (nd 4, probe = step size, from dg/dgh; 2 and 4 passes)
export CUDA_VISIBLE_DEVICES=$1 RP=16 MB=5 SRC=../lafan_g1_20261227/lafB.npz
[ -f zh.done ] || TRK=h FB=.25/0 ../py2 e2g.py 0 40 1500 zh ../pilot29/rjxh.pt cem:1,24 cem:2,25 ref@inf:4,4 ref@inf:2,4 > zh.log 2>&1 && touch zh.done
while [ ! -f cdm.done ]; do sleep 20; done
B=$(CUDA_VISIBLE_DEVICES= ../py2 -c "
import json,numpy as np
R=json.load(open('cdm.json')); print(min(('cem:2,25','cem:3,17','cem:5,10'),key=lambda k:np.log(R[k+'~0.8/0.3']['glob']).mean()))" | tail -n 1)
[ -f zm.done ] || FB=.8/.3 ../py2 e2g.py 0 40 1500 zm ../pilot29/rjx.pt cem:1,24 cem:2,12 $B ref@inf:4,4 ref@inf:2,4 > zm.log 2>&1 && touch zm.done
