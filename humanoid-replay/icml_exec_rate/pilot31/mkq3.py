"""the frozen runs of the third blind test as queue lines -> q3c.txt (HoloMotion), q3ch.txt (Humanoid-GPT). J1=1: every command is judged alone, with the same 64 start noises"""
import sys,json,numpy as np
S=json.load(open('settings3.json'))     # CM: damping of the model-based ILC per tracker, CEM: rounds, robots and options of the whole-motion search with eight executions per tracker
C='mb=1,irl=1,wg=3,r=.5,upd=3,chk=0'
OLD=C+',cj=1,lam=.003,up=1'             # second version without its final check
OPT='js=1,up=4,dn=.25,mn=1,kp=.5,fs=1,po=1e6,da=8'      # third version; rf=4 with two replays per command, rf=0 with one
rng=np.random.default_rng(2031); PL=[f'load={rng.uniform(0,6):.1f},fric={rng.uniform(.5,1.2):.2f},kp={rng.uniform(.8,1.2):.2f},kd={rng.uniform(.8,1.3):.2f},arm={rng.uniform(.7,1.5):.2f},com={rng.uniform(-.03,.03):.3f},lat={rng.integers(0,4)}' for _ in range(5)]
H='../lafan_g1_20261227/htc.npz'; a='0 60 1500'
def lines(h):
    p='TRK=h ' if h else ''; x='_h' if h else ''; net='r2h_c2.pt' if h else 'r2_c2.pt'; cm='r2ch_1000_0.3.pt' if h else 'r2cm_1000_0.3.pt'; ca='r2chall_all_0.03.pt' if h else 'r2cmall_all_0.03.pt'; old='../pilot29/rjxh.pt' if h else '../pilot29/rjx.pt'; fb='.25/0' if h else '.8/.3'; el='m' if h else 'w'; lc=S['CM'][x]; ce=S['CEM'][x]
    q=f'{p}SRC={H} RP=64 J1=1 '; N=lambda l,r:f'{C},{OPT},lam={l},rf={r}'; L=[]
    for sd in (100,201,202):
        s=f'SEED={sd} '; sv='SAVE=1 ' if sd==100 else ''; no=' none' if sd==100 else ''
        L+=[f'{q}{s}{sv}AB=1 M0=2 b3_1s{sd}{x}.log edit7.py {a} b3_Hs{sd}{x} {net} "24 1 2" {N(.003,4)}{no}',
            f'{q}{s}AB=1 M0=2 b3_2s{sd}{x}.log edit7.py {a} b3_Hs{sd}{x} {net} "9 1 2" {N(.003,4)}',
            f'{q}{s}AB=1 M0=1 b3_3s{sd}{x}.log edit7.py {a} b3_Hs{sd}{x} {net} "6 1 1" {N(.003,0)}']
    A=[f'{q}MB=5 FB={fb} b3_4{x}.log ../pilot30/e2i2.py {a} b3_Hws{x} {old} ref@seq:4,80,40,20 ref@icem:8,40,140,.6,0 ref@icem:4,18,140,.6,0',
        f'{q}SAVE=1 AB=1 SNAP=1,2,4,8,16 b3_5{x}.log wcem2.py {a} b3_Hcem{x} {net} "16 40" el={el},s=.4,nd=40',
        f'{q}AB=1 M0=2 b3_8{x}.log edit5.py {a} b3_Hold{x} {net} "9 1 2" {OLD}',
        f'{q}AB=1 M0=2 b3_9{x}.log edit5.py {a} b3_Hold{x} {net} "24 1 2" {OLD}',
        f'{q}AB=1 M0=2 b3_10{x}.log edit7.py {a} b3_Hcm{x} {cm} "9 1 2" {N(lc,4)}',
        f'{q}AB=1 M0=2 b3_6{x}.log edit7.py {a} b3_Hb3{x} {net} "3 3 2" {N(".003/.03/.3",4)}',
        f'{q}AB=1 M0=2 b3_7{x}.log edit7.py {a} b3_Hb3{x} {net} "8 3 2" {N(".003/.03/.3",4)}',
        f'{q}AB=1 M0=2 b3_11{x}.log edit7.py {a} b3_Hcu{x} {cm} "9 1 2" {N(lc,4)},upd=0',
        f'{q}AB=1 M0=2 b3_12{x}.log edit7.py {a} b3_Hca{x} {ca} "9 1 2" {N(lc,4)}',
        f'{q}AB=1 b3_13{x}.log one.py {a} b3_Hone{x} {net} "1 1,2,4,10" '+' '.join(f'mb=1,irl=1,wg=3,r=.5,lam={l}' for l in ('.003','.03','.3')),
        f'{q}AB=1 b3_14{x}.log ilc.py {a} b3_Hilc{x} 19 1 kj=.3,kr=.3,kh=.3']
    R=N(.03,0); B=[]
    for i,P in enumerate(PL):
        i+=7; r=f'{q}PLANT={P} AB=1 '
        B+=[f'{r}M0=1 b3_P{i}a{x}.log edit7.py {a} b3_P{i}{x} {net} "7 1 1" {R} none',
            f'{r}b3_P{i}b{x}.log jud.py {a} b3_P{i}tr{x} b3_Hs100{x}_0.pt',
            f'{r}b3_P{i}c{x}.log ilc.py {a} b3_P{i}ilc{x} 7 1 kj=.1,kr=.1,kh=.3',
            f'{r}M0=1 b3_P{i}d{x}.log edit7.py {a} b3_P{i}cm{x} {cm} "7 1 1" {R}',
            f'{r}b3_P{i}e{x}.log wcem2.py {a} b3_P{i}cem{x} {net} "{ce[0]}" {ce[1]}']
    return L[:3]+A[:5]+L[3:]+B+A[5:]
if __name__=='__main__':
    for h,f in ((0,'q3c.txt'),(1,'q3ch.txt')): open(f,'w').write('\n'.join(lines(h))+'\n')
    print(len(lines(0)),PL)