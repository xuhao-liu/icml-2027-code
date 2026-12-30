V='mb=1,wg=3,r=.5,upd=3,lam=.003,chk=0,up=4,dn=.25,mn=1,rf=8,kp=.5'; W='mb=1,irl=1,wg=3,r=.5,upd=3,lam=.003,chk=0'
for q in '23':
    h=q=='2'; P='TRK=h ' if h else ''; X='_h' if h else ''; M='r2h_c2.pt' if h else 'r2_c2.pt'; O=f'{P}SRC=../lafan_g1_20261227/lafB.npz RP=16 AB=1 M0=2 '; T=f'{P}SRC=../lafan_g1_20261227/htb.npz RP=16 AB=1 M0=2 '
    a=T+f'd7_T20{X}.log edit6.py 0 60 1500 d7_T{X} {M} "9 1 2" {V},irl=1,cf=2 {V},irl=0,wl=0,cf=2 {V},irl=1,wl=0,cf=2 {W},up=4,dn=1,rf=0,kp=.5,cf=2'; b=O+f'd7_O50{X}.log edit6.py 0 40 1500 d7_O{X} {M} "24 1 2" {V},irl=1,cf=4 {V},irl=0,wl=0,cf=4 {V},irl=1,wl=0,cf=4'
    L=open(f'q{q}.txt').read().split('\n'); L=[a if 'd7_T20' in l else b if 'd7_O50' in l else l for l in L]; open(f'q{q}.txt','w').write('\n'.join(L)); print(sum('d7_T20' in l for l in L))
