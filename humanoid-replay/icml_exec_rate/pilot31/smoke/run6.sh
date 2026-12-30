cd /data/private/user8/opensource/icml_exec_rate/pilot31
export CUDA_VISIBLE_DEVICES=2 SRC=../lafan_g1_20261227/htb.npz RP=4 AB=1
SAVE=1 PRED=smoke/pe.pt ../py2 one.py 0 6 600 smoke/one r2_c2.pt "0 1,3" mb=1,irl=1,wg=3,r=.5,lam=.003 mb=1,irl=1,wg=3,r=.5,lam=.03 > smoke/s10.log 2>&1
M0=2 U0F=smoke/one_0_.003.pt U0K=K3 ../py2 edit7.py 0 6 600 smoke/s1 r2_c2.pt "1 1 2" mb=1,irl=1,wg=3,r=.5,upd=3,lam=.003,chk=0,up=4,js=1 > smoke/s11.log 2>&1
