cd /data/private/user8/opensource/icml_exec_rate/pilot31
export CUDA_VISIBLE_DEVICES=3 SRC=../lafan_g1_20261227/htb.npz RP=4 AB=1
C=mb=1,irl=1,wg=3,r=.5,upd=3,chk=0,js=1
M0=2 ../py2 edit7.py 0 6 600 smoke/s1 r2_c2.pt "5 1 2" $C,lam=.003,up=4,kp=.5,rf=4,cf=1 $C,lam=.003,up=4,kp=.5,rf=4,cf=1,ms=.2,mk=1,bt=10,kq=1.28 none > smoke/s1.log 2>&1
M0=2 ../py2 edit7.py 0 6 600 smoke/s1 r2_c2.pt "2 3 2" $C,lam=.003/.03/.3,up=4,kp=.5,rf=4,cf=1,ms=.2,mk=1,bt=10 > smoke/s2.log 2>&1
M0=1 ../py2 edit7.py 0 6 600 smoke/s1 r2_c2.pt "5 1 1" $C,lam=.01,up=4,kp=.5,rf=3,cf=1,ms=.2,mk=1,bt=10,kq=1.28 > smoke/s3.log 2>&1
