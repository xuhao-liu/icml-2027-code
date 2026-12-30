cd /data/private/user8/opensource/icml_exec_rate/pilot31; export CUDA_VISIBLE_DEVICES= FT=32 TT=16 SRC=../lafan_g1_20261227/g1m.npz
../py2 fcpu.py delta.py 0 43 1000 r2_c2.pt > delta.txt 2>&1
TRK=h ../py2 fcpu.py delta.py 0 43 1000 r2h_c2.pt > delta_h.txt 2>&1
