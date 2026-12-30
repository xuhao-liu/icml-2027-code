cd /data/private/user8/opensource/icml_exec_rate/pilot31
export CUDA_VISIBLE_DEVICES=2 GB=512
../py2 gen_e.py /dev/shm/xr31/esm 1 1 r2_b2.pt > smoke/s4.log 2>&1
../py2 tr_e.py smoke/pe.pt 1000 /dev/shm/xr31/esm > smoke/s5.log 2>&1
SRC=../lafan_g1_20261227/htb.npz RP=4 AB=1 ../py2 one.py 0 6 600 smoke/one r2_c2.pt "1 1,3" mb=1,irl=1,wg=3,r=.5,lam=.003 > smoke/s6.log 2>&1
PRED=smoke/pe.pt SRC=../lafan_g1_20261227/g1m.npz PSRC=../lafan_g1_20261227/lafA.npz ../py2 info_pri.py 0 4 500 smoke/pri r2_c2.pt 1 zero:pri=1 vec J1:pri=1 a16:nd=3,sg=1,rho=1,pri=1 s16:nd=3,sg=1,rho=1 > smoke/s7.log 2>&1
GB=32 FBK=1 ../py2 gen3iv.py /dev/shm/xr31/ivsm 7 1 r2_b2.pt > smoke/s8.log 2>&1
X=1 ../py2 cm3.py /dev/shm/xr31/ivsm /dev/shm/xr31/ivsm 1000 smoke/iv .03 iv > smoke/s9.log 2>&1
