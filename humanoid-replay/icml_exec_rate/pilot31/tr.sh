cd /data/private/user8/opensource/icml_exec_rate/pilot31; while pgrep -f "[x]fig.py" >/dev/null; do sleep 3; done
export CUDA_VISIBLE_DEVICES= SRC=../lafan_g1_20261227/g1m.npz FT=48 TT=16
../py2 fcpu.py trace.py 0 43 1000 bl_G_0.pt trace.json > trace.txt 2>&1
TRK=h ../py2 fcpu.py trace.py 0 43 1000 bl_G_h_0.pt trace_h.json > trace_h.txt 2>&1
