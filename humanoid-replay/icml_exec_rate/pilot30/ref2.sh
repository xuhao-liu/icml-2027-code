#!/bin/sh
# recalibrated forecasts of test S without the stale-covariance bug of refS.py, and the closed form of theorem 1
export CUDA_VISIBLE_DEVICES=2 NB=16 SRC=../lafan_g1_20261227/lafB.npz; C=/data/private/user8/opensource/icml_exec_rate/pilot26
export CH=$C/c5.pt; for q in c cr; do ../py2 refS2.py 40 16 1500 400 R2m$q ../pilot29/S dg $q > R2m$q.log 2>&1; done; for q in i a; do ../py2 refL.py 40 16 1500 400 Lm$q ../pilot29/S dg $q > Lm$q.log 2>&1; done
export TRK=h CH=$C/c5h.pt; for q in c cr; do ../py2 refS2.py 40 16 1500 400 R2h$q ../pilot29/Sh dgh $q > R2h$q.log 2>&1; done; for q in i a; do ../py2 refL.py 40 16 1500 400 Lh$q ../pilot29/Sh dgh $q > Lh$q.log 2>&1; done
