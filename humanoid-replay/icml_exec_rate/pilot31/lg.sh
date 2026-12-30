#!/bin/sh
for f in "$@"; do echo "== $f"; grep -v "^Module\|^Warp\|^      \|CUDA\|Devices\|Kernel\|cpu\|cuda:0\|/.warp/\|clips long\|^used" $f | tail -${N:-30}; done
