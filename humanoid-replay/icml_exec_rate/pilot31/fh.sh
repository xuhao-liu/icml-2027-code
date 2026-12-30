cd /data/private/user8/opensource/icml_exec_rate/pilot31; export CUDA_VISIBLE_DEVICES=$1 SRC=../lafan_g1_20261227/lafA.npz AB=1 RP=2; X=$2; N=$3
S="mb=1,irl=1,wg=3,lam=.003/.03/.3,upd=3,r=.5,cj=1,chk=0"; [ "$TRK" = h ] && R=r2h_c2.pt || R=r2_c2.pt
rm -f $X.json; ../py2 hyb.py 0 1 1500 $X $R "$N" "$S" "$S,upd=3.0" "$S,upd=3.00" > $X.txt 2>&1
