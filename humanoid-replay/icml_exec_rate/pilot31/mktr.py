X='/dev/shm/xr31/'; H='SRC=../lafan_g1_20261227/htb.npz RP=16'; C='mb=1,irl=1,wg=3,r=.5,upd=3,lam=.003,cj=1,up=1,chk=0'
for g,x,p,k in ((3,'','','m'),(2,'_h','TRK=h ','h')):
    n='r2' if k=='m' else 'r2h'; cp='r2cm' if k=='m' else 'r2ch'
    L=[f'{p}GB=128 FBK=1 g7{x}.log gen3iv.py {X}b{k}iv 7 6 {n}_b2.pt',
       f'{p}GB=128 g8{x}.log gen3iv.py {X}b{k}ex 7 6 {n}_b2.pt',
       f'{p}X=1 iv1{x}.log cm3.py {X}b{k}iv {X}b{k}ex 1000,10000,all {cp}iv .03,.3 iv',
       f'{p}X=1 iv2{x}.log cm3.py {X}b{k}iv {X}b{k}ex 1000,10000,all {cp}fb .03,.3 ols',
       f'{p}X=1 iv3{x}.log cm3.py {X}b{k}ex {X}b{k}ex 1000,10000,all {cp}ex .03,.3 ols',
       f'{p}RMAX=0 iv4{x}.log cm3.py {X}b{k} {X}b{k} 1000,10000,all {cp}s0 .03,.3 ols',
       f'{p}X=1 iv5{x}.log cm3.py {X}b{k} {X}b{k} all {cp}all .003,.03,.3 ols',
       f'{p}NRUN=4 NHID=4096 RANK=1536 LR=6e-4 RMAX=0 t13{x}.log tr3.py {n}_s0.pt 50000 {X}b{k}4',
       f'{p}NRUN=4 NHID=4096 RANK=1536 LR=6e-4 MASK=ref t14{x}.log tr3.py {n}_ref.pt 50000 {X}b{k}4',
       f'{p}NRUN=4 NHID=4096 RANK=1536 LR=6e-4 MASK=e t15{x}.log tr3.py {n}_noe.pt 50000 {X}b{k}4']
    for nm in ('s0','ref','noe'): L.append(f'{p}{H} AB=1 M0=2 e1_{nm}{x}.log edit7.py 0 60 1500 e1_{nm}{x} {n}_{nm}.pt "9 1 2" {C}')
    L.append(f'{p}{H} AB=1 M0=2 e1_c2{x}.log edit7.py 0 60 1500 e1_c2{x} {n}_c2.pt "9 1 2" {C}')
    for nm in (f'{cp}iv_all_0.03',f'{cp}fb_all_0.03',f'{cp}ex_all_0.03',f'{cp}s0_1000_0.3',f'{cp}all_all_0.03'): L.append(f'{p}{H} AB=1 M0=2 e1_{nm}.log edit7.py 0 60 1500 e1_{nm} {nm}.pt "9 1 2" {C}')
    open(f'tr_{g}.txt','w').write('\n'.join(L)+'\n'); print(len(L))
