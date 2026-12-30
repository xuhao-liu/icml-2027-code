cd /data/private/user8/opensource/icml_exec_rate/pilot31; export CUDA_VISIBLE_DEVICES= TRK=h FT=32 TT=8 SRC=../lafan_g1_20261227/htb.npz RP=2 AB=1 M0=2
date; ../py2 fcpu.py edit7.py 0 2 500 smoke/fc7 r2h_c2.pt "2 1 2" mb=1,irl=1,wg=3,r=.5,upd=3,chk=0,js=1,up=4,dn=.25,mn=1,kp=.5,fs=1,po=1e6,da=8,rf=4,lam=.003; date
