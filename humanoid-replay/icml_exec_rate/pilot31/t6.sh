cd /data/private/user8/opensource/icml_exec_rate/pilot31
B='mb=1,irl=1,wg=3,r=.5,upd=3,lam=.003,chk=8,nb=4'
CUDA_VISIBLE_DEVICES=3 SRC=../lafan_g1_20261227/lafB.npz RP=4 AB=2 M0=2 timeout 280 ../py2 edit6.py 0 4 1500 /dev/shm/t6 r2_c2.pt "5 1 2" $B,up=1 $B,up=4,dn=.25,mn=1,rf=8,kp=.5 > t6.txt 2>&1; rm -f /dev/shm/t6*
