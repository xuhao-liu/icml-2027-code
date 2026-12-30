#!/bin/bash
# queuecpu.sh : processor cores only (fcpu.py), qcpu4.txt; runs the lines of q$gpu.txt one after the other (new lines may be appended while it runs); a line = "ENV=.. log script args"
g=$1; i=0
while true; do
  n=$(wc -l < qcpu4.txt); if [ $i -ge $n ]; then sleep 10; [ -e qcpu4.stop ] && exit; continue; fi
  i=$((i+1)); l=$(sed -n ${i}p qcpu4.txt); [ -z "$l" ] && continue; case "$l" in \#*) continue;; esac
  echo "$(date +%H:%M:%S) start $l" >> qcpu4.done
  env CUDA_VISIBLE_DEVICES= FT=64 TT=24 SRC=../lafan_g1_20261227/lafA.npz bash -c "eval \"$(printf '%s' "$l" | sed 's/^\(\([A-Z0-9_]*=[^ ]* \)*\)\([^ ]*\) \(.*\)$/env \1 ..\/py2 fcpu.py \4 > \3 2>\&1/' | sed 's/"/\\"/g')\""
  echo "$(date +%H:%M:%S) end $?" >> qcpu4.done
done
