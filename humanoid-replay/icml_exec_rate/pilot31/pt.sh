#!/bin/sh
# pt.sh trk gpu : all changed robots one after the other
for p in "" "load=3" "load=6" "fric=.6" "kp=.85" "kd=1.3" "lat=1" "lat=2" "arm=1.5" "com=.03" "load=3,fric=.7,kp=.9,lat=1"; do PLANT="$p" TRK=$1 ../py2 ptest.py 0 20 1000 2>&1 | grep "unedited\|Error\|total mass" ; done; echo JOB_OK
