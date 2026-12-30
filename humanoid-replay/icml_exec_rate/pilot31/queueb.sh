#!/bin/bash
# queueb.sh gpu : second runner of the same GPU, reads q{gpu}b.txt
g=$1; i=0
while true; do
  n=$(wc -l < q${g}b.txt); if [ $i -ge $n ]; then sleep 10; [ -e q${g}b.stop ] && exit; continue; fi
  i=$((i+1)); l=$(sed -n ${i}p q${g}b.txt); [ -z "$l" ] && continue; case "$l" in \#*) continue;; esac
  echo "$(date +%H:%M:%S) start $l" >> q${g}b.done
  env CUDA_VISIBLE_DEVICES=$g SRC=../lafan_g1_20261227/lafA.npz bash -c "eval \"$(printf '%s' "$l" | sed 's/^\(\([A-Z0-9_]*=[^ ]* \)*\)\([^ ]*\) \(.*\)$/env \1 ..\/py2 \4 > \3 2>\&1/' | sed 's/"/\\"/g')\""
  echo "$(date +%H:%M:%S) end $?" >> q${g}b.done
done
