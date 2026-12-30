"""the frozen runs as queue lines; mkq.py > qb.txt (HoloMotion) and qbh.txt (Humanoid-GPT)"""
import numpy as np
S='mb=1,irl=1,wg=3,lam=.003/.03/.3,upd=3,r=.5,cj=1'; SER='mb=1,irl=1,wg=3,lam=.03,upd=3,cj=1,chk=0,r=.3'
B='../lafan_g1_20261227/lafB.npz'; G='../lafan_g1_20261227/g1m.npz'
rng=np.random.default_rng(2027); PL=['load=4,fric=.7,kp=.85,kd=1.2,lat=1']
for _ in range(3): PL.append(f'load={rng.uniform(0,6):.1f},fric={rng.uniform(.5,1.2):.2f},kp={rng.uniform(.8,1.2):.2f},kd={rng.uniform(.8,1.3):.2f},arm={rng.uniform(.7,1.5):.2f},com={rng.uniform(-.03,.03):.3f},lat={rng.integers(0,4)}')
def lines(h):
    p='TRK=h ' if h else ''; x='_h' if h else ''; net='r2h_c2.pt' if h else 'r2_c2.pt'; cm='r2ch_1000_0.3.pt' if h else 'r2cm_1000_0.3.pt'; old='../pilot29/rjxh.pt' if h else '../pilot29/rjx.pt'; fb='.25/0' if h else '.8/.3'; el='m' if h else 'w'; L=[]
    for tag,src,first,m,T in (('L',B,96,16,1500),('G',G,0,43,1000)):
        a=f'{first} {m} {T}'; q=f'{p}SRC={src} RP=16 '
        L+=[f'{q}AB=1 bl_{tag}1{x}.log edit.py {a} bl_{tag}{x} {net} "3 3 2" {S},chk=0 none',
            f'{q}AB=1 SAVE=1 bl_{tag}2{x}.log edit.py {a} bl_{tag}{x} {net} "8 3 4" {S},chk=8',
            f'{q}AB=1 M0=1 bl_{tag}3{x}.log edit.py {a} bl_{tag}{x} {net} "2 3 1" {S},chk=0',
            f'{q}AB=1 bl_{tag}4{x}.log edit.py {a} bl_{tag}cm{x} {cm} "3 3 2" {S},chk=0',
            f'{q}AB=1 bl_{tag}5{x}.log edit.py {a} bl_{tag}cm{x} {cm} "8 3 4" {S},chk=8',
            f'{q}AB=1 SNAP=1,2,4,8,16 bl_{tag}6{x}.log wcem2.py {a} bl_{tag}{x} {net} "16 40" el={el},s=.4,nd=40',
            f'{q}MB=5 FB={fb} bl_{tag}7{x}.log ../pilot30/e2i2.py {a} bl_{tag}ws{x} {old} ref@icem:8,40,140,.6,0 ref@icem:4,18,140,.6,0 ref@seq:4,80,40,20',
            f'{q}AB=1 bl_{tag}8{x}.log ilc.py {a} bl_{tag}ilc{x} 19 1 kj=.3,kr=.3,kh=.3']
        L+=[f'{q}AB=1 SEED={s} bl_{tag}s{s}{x}.log edit.py {a} bl_{tag}s{s}{x} {net} "3 3 2" {S},chk=0' for s in (201,202)]
    a='0 43 1000'; q=f'{p}SRC={G} '; sc='s64:nd=3,sg=1,rho=1 s64:nd=8,sg=1,rho=1 s16:nd=3,sg=1,rho=1 S64:nd=8,sg=1,rho=.3' if h else 's64:nd=3,sg=.3,rho=1 s64:nd=8,sg=1,rho=1 s64:nd=3,sg=1,rho=1 s16:nd=3,sg=.3,rho=1 S64:nd=8,sg=1,rho=.3'
    L+=[f'{q}bl_i{x}.log info.py {a} bl_i{x} {net} 1 vec J1 J2 J4 J8 R4 off {sc}']
    for i,P in enumerate(PL):
        r=f'{q}PLANT={P} RP=16 AB=1 '
        L+=[f'{r}M0=1 bl_P{i}a{x}.log edit.py {a} bl_P{i}{x} {net} "7 1 1" {SER} none',
            f'{r}bl_P{i}b{x}.log jud.py {a} bl_P{i}tr{x} bl_G{x}_0.pt',
            f'{r}bl_P{i}c{x}.log ilc.py {a} bl_P{i}ilc{x} 7 1 kj=.1,kr=.1,kh=.3',
            f'{r}bl_P{i}d{x}.log wcem2.py {a} bl_P{i}cem{x} {net} "2 4" el=m,s=.4,nd=40']
    q=f'{p}SRC={B} RP=16 '; a='0 40 1500'
    L+=[f'{q}AB=1 bl_O1{x}.log edit.py {a} bl_O{x} {net} "3 3 2" {S},chk=0 none',f'{q}AB=1 bl_O2{x}.log edit.py {a} bl_O{x} {net} "8 3 4" {S},chk=8']
    a='0 43 1000'; q=f'{p}SRC={G} RP=16 '; t='h' if h else ''; N=lambda k:f'r2{t}_{k}.pt'
    L+=[f'{q}AB=1 NOFB=1 bl_A1{x}.log edit.py {a} bl_Anofb{x} {net} "3 3 2" {S},chk=0',f'{q}AB=3 bl_A2{x}.log edit.py {a} bl_Avar{x} {net} "3 3 2" {S},chk=0,upd=0 {S},chk=0,irl=0 {S},chk=0,wl=0']
    L+=[f'{q}AB=1 bl_A{k}{x}.log edit.py {a} bl_A{k}{x} {N(k)} "3 3 2" {S},chk=0' for k in ('fb','nf','n30k','n100k','n300k')]
    L+=[f'{q}AB=1 SNAP=32,64 bl_C64{x}.log wcem2.py {a} bl_C64{x} {net} "64 40" el={el},s=.4,nd=40']
    return L
open('qb.txt','w').write('\n'.join(lines(0))+'\n'); open('qbh.txt','w').write('\n'.join(lines(1))+'\n'); print('\n'.join(PL))
