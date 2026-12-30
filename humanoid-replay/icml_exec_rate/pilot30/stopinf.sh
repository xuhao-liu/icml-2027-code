#!/bin/sh
# infj.sh would start the HoloMotion half again; jn.sh does that on card 3
export XDG_RUNTIME_DIR=/run/user/$(id -u); while [ ! -f jh.done ]; do sleep 1; done; systemctl --user stop xr-infj
