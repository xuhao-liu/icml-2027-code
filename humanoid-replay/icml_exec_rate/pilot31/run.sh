#!/bin/sh
# run.sh unit gpu logfile args... : one python job as a systemd user unit
export XDG_RUNTIME_DIR=/run/user/$(id -u); u=$1; g=$2; l=$3; shift 3
systemctl --user reset-failed xr-$u 2>/dev/null
systemd-run --user --quiet --unit=xr-$u --working-directory=$PWD --setenv=CUDA_VISIBLE_DEVICES=$g --setenv=SRC=${SRC:-../lafan_g1_20261227/lafA.npz} --setenv=TRK=${TRK:-} --setenv=AB=${AB:-6} --setenv=SAVE=${SAVE:-} --setenv=PLANT=${PLANT:-} --setenv=RP=${RP:-16} $(for v in RANK NHID KF NOE SRC2 FRAC BS LR SRCS GB NB NRUN DROP M0 U0F U0K SEED LAST SNAP FBK; do eval x=\$$v; [ -n "$x" ] && echo "--setenv=$v=$x"; done) /bin/sh -c "exec ../py2 $(printf "'%s' " "$@") > $l 2>&1"
