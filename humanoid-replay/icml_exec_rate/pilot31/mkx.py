"""runs that the referees of the third version asked for (after the third blind test, on its motions; exploratory) -> x2.txt (Humanoid-GPT), x3.txt (HoloMotion)"""
t=open('tr3.py').read(); a="va=torch.nonzero(va)[:,0]"; assert t.count(a)==1; open('tr3al.py','w').write(t.replace(a,"va=torch.nonzero(va&use)[:,0]"))
O='mb=1,irl=1,wg=3,r=.5,chk=0,js=1,up=4,dn=.25,mn=1,kp=.5,fs=1,po=1e6,da=8,lam=.003,rf=4'; a='0 60 1500'
def lines(h):
    p='TRK=h ' if h else ''; x='_h' if h else ''; n=lambda s:('r2h_' if h else 'r2_')+s+'.pt'; q=f'{p}SRC=../lafan_g1_20261227/htc.npz RP=64 J1=1 '; L=[]
    L+=[f'{p}SRC=../lafan_g1_20261227/g1m.npz i9{x}.log info_syn.py 0 43 1000 i9{x} {n("ref")} 1 vec s64:nd=3,sg=1,rho=1 s64:nd=8,sg=1,rho=1 s64:nd=8,sg=1,rho=.03,syn=1 s64:sg=1,rho=.03,syn=1 s64:nd=8,sg=1,rho=.1,syn=2 s64:nd=8,sg=1,rho=.3,syn=2 s64:sg=1,rho=.3,syn=2',
        f'{q}SEED=100 READ=all AB=2 M0=2 b3y_1{x}.log edit8.py {a} b3y_Rall{x} {n("ref")} "9 1 2" {O},upd=0 {O},upd=3',
        f'{q}SEED=100 READ=off AB=1 M0=2 b3y_2{x}.log edit8.py {a} b3y_Roff{x} {n("ref")} "9 1 2" {O},upd=0',
        f'{q}SEED=100 READ=off AB=1 M0=2 b3y_3{x}.log edit8.py {a} b3y_Roff{x} {n("ref")} "24 1 2" {O},upd=0',
        f'{q}SEED=100 READ=all AB=1 M0=2 b3y_4{x}.log edit8.py {a} b3y_Rall{x} {n("ref")} "24 1 2" {O},upd=0',
        f'{p}NRUN=4 NHID=4096 RANK=1536 LR=6e-4 RMAX=0 SRC2=A,L t15{x}.log tr3al.py {n("al")} 50000 /dev/shm/xr31/{"bh4" if h else "bm4"}']
    for s in (100,201,202):
        for net,k in (('al',5),('s0',6)): L+=[f'{q}SEED={s} AB=1 M0=2 b3y_{k}a{s}{x}.log edit7.py {a} b3y_{net}{s}{x} {n(net)} "24 1 2" {O},upd=3',f'{q}SEED={s} AB=1 M0=2 b3y_{k}b{s}{x}.log edit7.py {a} b3y_{net}{s}{x} {n(net)} "9 1 2" {O},upd=3']
    return L
def abl(s): # which part of the third version lowers the falls with 50 replays (Humanoid-GPT)
    q=f'TRK=h SRC=../lafan_g1_20261227/htc.npz RP=64 J1=1 SEED={s} AB=2 M0=2 '; return [f'{q}b3y_7{c}{s}_h.log edit7.py {a} b3y_abl{c}{s}_h r2h_c2.pt "24 1 2" {O},upd=3,{u} {O},upd=3,{v}' for c,u,v in (('a','js=0,ab=js','rf=0,ab=rf'),('b','kp=0,ab=kp','up=1,dn=1,da=0,ab=lam'))]
open('x2.txt','w').write('\n'.join(lines(1)+abl(100)+abl(201))+'\n'); open('x3.txt','w').write('\n'.join(lines(0)+abl(202))+'\n')