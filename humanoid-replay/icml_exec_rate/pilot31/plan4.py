B='mb=1,irl=1,wg=3,r=.5,upd=3,lam=.003,chk=0'
for q in '23':
    h=q=='2'; P='TRK=h ' if h else ''; X='_h' if h else ''; M='r2h_c2.pt' if h else 'r2_c2.pt'; O=f'{P}SRC=../lafan_g1_20261227/lafB.npz RP=16 AB=1 M0=2 '; T=f'{P}SRC=../lafan_g1_20261227/htb.npz RP=16 AB=1 M0=2 '
    new=[T+f'd7_T20{X}.log edit6.py 0 60 1500 d7_T{X} {M} "9 1 2" {B},up=4,dn=.25,mn=1,rf=8,kp=.5,cf=2 {B},up=4,dn=1,rf=0,kp=.5,cf=2 {B},up=4,dn=.25,mn=1,rf=0,kp=0,cf=0',
         O+f'd7_O50{X}.log edit6.py 0 40 1500 d7_O{X} {M} "24 1 2" {B},up=4,dn=.25,mn=1,rf=8,kp=.5,cf=4 {B},up=2,dn=.5,mn=1,rf=8,kp=.5,cf=4']
    L=open(f'q{q}.txt').read().split('\n'); k=[i for i,l in enumerate(L) if 'd6_O50' in l][-1]; L[k+1:k+1]=new; open(f'q{q}.txt','w').write('\n'.join(L))
