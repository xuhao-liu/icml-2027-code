#!/bin/sh
# usage: g.sh card out first m T resp arm...   (env passed through)
export CUDA_VISIBLE_DEVICES=$1; shift; o=$1; f=$2; m=$3; T=$4; r=$5; shift 5; exec ../py2 e2g.py $f $m $T $o $r "$@" > $o.log 2>&1
