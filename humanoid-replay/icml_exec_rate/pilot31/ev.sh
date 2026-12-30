export CUDA_VISIBLE_DEVICES=3 SRC=../lafan_g1_20261227/lafA.npz
TRK=h ../py2 ev2.py /dev/shm/xr31/bh4/2_00005.pt r2h_fb.pt r2h_nf.pt r2h_n30k.pt r2h_n100k.pt r2h_n300k.pt r2h_c2.pt > ev2h.log 2>&1
TRK=h ../py2 ev2.py /dev/shm/xr31/bhf/3_00002.pt r2h_fb.pt r2h_nf.pt r2h_c2.pt > ev2hf.log 2>&1
../py2 ev2.py /dev/shm/xr31/bm4/2_00005.pt r2_fb.pt r2_nf.pt r2_n30k.pt r2_n100k.pt r2_n300k.pt r2_c2.pt > ev2.log 2>&1
../py2 ev2.py /dev/shm/xr31/bmf/3_00002.pt r2_fb.pt r2_nf.pt r2_c2.pt > ev2f.log 2>&1
