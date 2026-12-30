#!/bin/bash
i=0; while read -r l; do [ -z "$l" ] && continue
env CUDA_VISIBLE_DEVICES=3 bash -c "eval \"$(printf '%s' "$l" | sed 's/^\(\([A-Z0-9_]*=[^ ]* \)*\)\([^ ]*\) \(.*\)$/env \1 ..\/py2 \4 > \3 2>\&1/' | sed 's/"/\\"/g')\"" < /dev/null; echo "$? $l" >> dry/done.txt; done < dry.txt; echo ALL >> dry/done.txt
