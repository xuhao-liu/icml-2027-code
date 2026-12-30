#!/bin/sh
# short summary: setting, geo, local, falls, steps, s/clip
for f in "$@"; do echo "== $f"; grep "| geo\|JOB_OK\|Error\|time {" $f | sed 's/ *| geo */ | /; s/mean *[0-9.]* | local */| /; s/falls */ /; s/offset cm repeatable//; s/replay/\//; s/  */ /g'; done
