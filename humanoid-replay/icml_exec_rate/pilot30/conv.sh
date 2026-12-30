#!/bin/sh
# design clips only (lafA). RAW=1 also judges before the final stage; FB with a second entry 0/0 shows the uncorrected drift
export CUDA_VISIBLE_DEVICES=${1:-2} RP=8 MB=5 RAW=1 SRC=../lafan_g1_20261227/lafA.npz
A="org:4,.2 fix:4,.2 fix:4,1 fix:4,5 cst:4,.2"; R=$(for x in $A; do printf 'ref@%s ' $x; done)
[ "$2" = h ] || FB=.8/.3,0/0 ../py2 e2r.py 0 20 1500 cvm ../pilot29/rjx.pt $R > cvm.log 2>&1
[ "$2" = m ] || TRK=h FB=.25/0,0/0 ../py2 e2r.py 0 20 1500 cvh ../pilot29/rjxh.pt $R > cvh.log 2>&1
