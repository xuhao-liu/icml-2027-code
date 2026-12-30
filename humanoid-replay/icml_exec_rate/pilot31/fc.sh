cd /data/private/user8/opensource/icml_exec_rate/pilot31; export CUDA_VISIBLE_DEVICES= SRC=../lafan_g1_20261227/lafA.npz AB=1 RP=2 FT=8 TT=8
S="mb=1,irl=1,wg=3,lam=.003/.03/.3,upd=3,r=.5,cj=1,chk=0"
rm -f fc1*.json
M0=1 ../py2 fcpu.py edit.py 0 1 1500 fc1a r2_c2.pt "2 3 1" "$S" "$S,upd=3.0" > fc1a.txt 2>&1
../py2 fcpu.py edit.py 0 1 1500 fc1b r2_c2.pt "3 3 2" "$S" "$S,upd=3.0" > fc1b.txt 2>&1
export TRK=h
M0=1 ../py2 fcpu.py edit.py 0 1 1500 fc1ah r2h_c2.pt "2 3 1" "$S" "$S,upd=3.0" > fc1ah.txt 2>&1
../py2 fcpu.py edit.py 0 1 1500 fc1bh r2h_c2.pt "3 3 2" "$S" "$S,upd=3.0" > fc1bh.txt 2>&1
