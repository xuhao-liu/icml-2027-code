"""the frozen runs of the second blind test as queue lines; mkq2.py -> qc.txt (HoloMotion) and qch.txt (Humanoid-GPT)"""
import numpy as np
F='mb=1,irl=1,wg=3,r=.5,upd=3,lam=.003,cj=1,up=1'; W='mb=1,irl=1,wg=3,lam=.003/.03/.3,upd=3,r=.5,cj=1'
H='../lafan_g1_20261227/htb.npz'
rng=np.random.default_rng(2029); PL=[f'load={rng.uniform(0,6):.1f},fric={rng.uniform(.5,1.2):.2f},kp={rng.uniform(.8,1.2):.2f},kd={rng.uniform(.8,1.3):.2f},arm={rng.uniform(.7,1.5):.2f},com={rng.uniform(-.03,.03):.3f},lat={rng.integers(0,4)}' for _ in range(3)]
SER='mb=1,irl=1,wg=3,upd=3,lam=.01,cj=1,up=1,chk=0,r=.5'
def lines(h):
    p='TRK=h ' if h else ''; x='_h' if h else ''; net='r2h_c2.pt' if h else 'r2_c2.pt'; cm='r2ch_1000_0.3.pt' if h else 'r2cm_1000_0.3.pt'; old='../pilot29/rjxh.pt' if h else '../pilot29/rjx.pt'; fb='.25/0' if h else '.8/.3'; el='m' if h else 'w'
    a='0 60 1500'; q=f'{p}SRC={H} RP=16 '; r2='r2h' if h else 'r2'
    L=[f'{q}AB=1 M0=2 SAVE=1 b2_1{x}.log edit5.py {a} b2_H{x} {net} "24 1 2" {F},chk=8,nb=4 none',
       f'{q}AB=1 M0=2 b2_2{x}.log edit5.py {a} b2_H{x} {net} "9 1 2" {F},chk=8,nb=4',
       f'{q}AB=1 M0=1 b2_3{x}.log edit5.py {a} b2_H{x} {net} "6 1 1" {F},chk=0',
       f'{q}MB=5 FB={fb} b2_4{x}.log ../pilot30/e2i2.py {a} b2_Hws{x} {old} ref@seq:4,80,40,20 ref@icem:8,40,140,.6,0 ref@icem:4,18,140,.6,0',
       f'{q}AB=1 SNAP=1,2,4,8,16 b2_5{x}.log wcem2.py {a} b2_H{x} {net} "16 40" el={el},s=.4,nd=40',
       f'{q}AB=1 b2_6{x}.log edit.py {a} b2_H{x} {net} "3 3 2" {W},chk=0',
       f'{q}AB=1 b2_7{x}.log edit.py {a} b2_H{x} {net} "8 3 4" {W},chk=8',
       f'{q}AB=1 M0=2 b2_8{x}.log edit5.py {a} b2_Hcm{x} {cm} "9 1 2" {F},chk=8,nb=4',
       f'{q}AB=1 M0=2 b2_9{x}.log edit5.py {a} b2_Hcm{x} {cm} "24 1 2" {F},chk=8,nb=4',
       f'{q}AB=1 b2_10{x}.log ilc.py {a} b2_Hilc{x} 19 1 kj=.3,kr=.3,kh=.3']
    for i,P in enumerate(PL): # changed robots: serial
        r=f'{q}PLANT={P} AB=1 '
        L+=[f'{r}M0=1 b2_P{i+4}a{x}.log edit5.py {a} b2_P{i+4}{x} {net} "7 1 1" {SER} none',
            f'{r}b2_P{i+4}b{x}.log jud.py {a} b2_P{i+4}tr{x} b2_H{x}_0.pt',
            f'{r}b2_P{i+4}c{x}.log ilc.py {a} b2_P{i+4}ilc{x} 7 1 kj=.1,kr=.1,kh=.3']
    # without a rule: ablations, data, seeds, the larger TTCO
    f=f'{F},chk=8,nb=4'
    L+=[f'{q}AB=1 M0=2 NOFB=1 b2_A1{x}.log edit5.py {a} b2_Anofb{x} {net} "9 1 2" {f}',
        f'{q}AB=1 M0=2 b2_A2{x}.log edit5.py {a} b2_Avar{x} {net} "9 1 2" {f},upd=0 {f},irl=0 {f},wl=0 {f},up=4 {f},cj=.3',
        f'{q}AB=1 M0=2 b2_A3{x}.log edit5.py {a} b2_Afb{x} {r2}_fb.pt "9 1 2" {f}',
        f'{q}AB=1 M0=2 b2_A4{x}.log edit5.py {a} b2_Anf{x} {r2}_nf.pt "9 1 2" {f}']
    L+=[f'{q}AB=1 M0=2 b2_D{n}{x}.log edit5.py {a} b2_D{n}{x} {r2}_n{n}k.pt "9 1 2" {f}' for n in (30,100,300)]
    L+=[f'{q}AB=1 M0=2 SEED={s} b2_s{s}{x}.log edit5.py {a} b2_Hs{s}{x} {net} "9 1 2" {f}' for s in (201,202)]
    L+=[f'{q}MB=5 FB={fb} b2_B{x}.log ../pilot30/e2i2.py {a} b2_Hbig{x} {old} ref@seq:8,160,40,20',
        f'{p}SRC=../lafan_g1_20261227/lafB.npz RP=16 AB=1 M0=2 b2_O1{x}.log edit5.py 0 40 1500 b2_O{x} {net} "9 1 2" {f}',
        f'{p}SRC=../lafan_g1_20261227/lafB.npz RP=16 AB=1 M0=2 b2_O2{x}.log edit5.py 0 40 1500 b2_O{x} {net} "24 1 2" {f}']
    return L
open('qc.txt','w').write('\n'.join(lines(0))+'\n'); open('qch.txt','w').write('\n'.join(lines(1))+'\n'); print(len(lines(0)),PL)