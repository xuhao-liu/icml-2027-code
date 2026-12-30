#!/bin/bash
# queue.sh gpu : runs the lines of q$gpu.txt one after the other (new lines may be appended while it runs); a line = "ENV=.. log script args"
g=$1; i=0
while true; do
  n=$(wc -l < q$g.txt); if [ $i -ge $n ]; then sleep 10; [ -e q$g.stop ] && exit; continue; fi
  i=$((i+1)); l=$(sed -n ${i}p q$g.txt); [ -z "$l" ] && continue; case "$l" in \#*) continue;; esac
  echo "$(date +%H:%M:%S) start $l" >> q$g.done
  env CUDA_VISIBLE_DEVICES=$g SRC=../lafan_g1_20261227/lafA.npz bash -c "eval \"$(printf '%s' "$l" | sed 's/^\(\([A-Z0-9_]*=[^ ]* \)*\)\([^ ]*\) \(.*\)$/env \1 ..\/py2 \4 > \3 2>\&1/' | sed 's/"/\\"/g')\""
  echo "$(date +%H:%M:%S) end $?" >> q$g.done
done
