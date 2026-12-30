#!/bin/sh
# f.sh name "iters L M" settings... : both trackers on the design clips
n=$1; shift; ./run.sh $n 2 $n.log ${ED:-ed3.py} ${FI:-0} ${NC:-20} 1500 $n ../pilot29/rjx.pt "$@"; TRK=h ./run.sh ${n}h 3 ${n}h.log ${ED:-ed3.py} ${FI:-0} ${NC:-20} 1500 ${n}h ../pilot29/rjxh.pt "$@"
