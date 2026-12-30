#!/bin/sh
# is the informed score-only rival behind because it only has scores, or because it is not solved jointly? same joint editor, trajectory replaced by projections
export CUDA_VISIBLE_DEVICES=2 RP=16 MB=5 SRC=../lafan_g1_20261227/lafB.npz
[ -f jh.done ] || TRK=h FB=.25/0 ../py2 e2j.py 0 40 1500 jh ../pilot29/rjxh.pt ref@jex:4,4 ref@jfd:4,4 ref@jfd:4,2 ref@jex:8,4 ref@jfd:8,4 > jh.log 2>&1 && touch jh.done
[ -f jm.done ] || FB=.8/.3 ../py2 e2j.py 0 40 1500 jm ../pilot29/rjx.pt ref@jex:4,4 ref@jfd:4,4 ref@jfd:4,2 ref@jex:8,4 ref@jfd:8,4 > jm.log 2>&1 && touch jm.done
