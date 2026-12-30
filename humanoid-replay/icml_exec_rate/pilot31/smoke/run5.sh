cd /data/private/user8/opensource/icml_exec_rate/pilot31
export CUDA_VISIBLE_DEVICES=2
SRC=../lafan_g1_20261227/htb.npz RP=4 AB=1 ../py2 one.py 0 6 600 smoke/one r2_c2.pt "1 1,3" mb=1,irl=1,wg=3,r=.5,lam=.003 > smoke/s6.log 2>&1
