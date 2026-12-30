cd /data/private/user8/opensource/icml_exec_rate/pilot31; export CUDA_VISIBLE_DEVICES= SRC=../lafan_g1_20261227/lafA.npz FT=6 TT=32
../py2 fcpu.py xfig.py 0 6 1500 r2_c2.pt .003 xfig.json > xfig.txt 2>&1
TRK=h ../py2 fcpu.py xfig.py 0 6 1500 r2h_c2.pt .003 xfig_h.json > xfig_h.txt 2>&1
