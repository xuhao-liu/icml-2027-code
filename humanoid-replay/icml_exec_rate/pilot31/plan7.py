V='mb=1,irl=1,wg=3,r=.5,upd=3,lam=.003,chk=0'
for q in '23':
    h=q=='2'; P='TRK=h ' if h else ''; X='_h' if h else ''; M='r2h_c2.pt' if h else 'r2_c2.pt'; O=f'{P}SRC=../lafan_g1_20261227/lafB.npz RP=16 AB=1 M0=2 '; T=f'{P}SRC=../lafan_g1_20261227/htb.npz RP=16 AB=1 M0=2 '
    a=T+f'd8_T20{X}.log edit6.py 0 60 1500 d8_T{X} {M} "9 1 2" {V},up=4,js=1 {V},up=1,js=1 {V},up=4,js=1,kp=.5,rf=4'; b=O+f'd8_O50{X}.log edit6.py 0 40 1500 d8_O{X} {M} "24 1 2" {V},up=4,dn=.25,mn=1,rf=8,kp=.5,cf=4,js=1 {V},up=4,rf=8,kp=.5,cf=4'
    L=open(f'q{q}.txt').read().split('\n'); k=[i for i,l in enumerate(L) if 'd7_T20' in l][-1]; L=[l for l in L if 'd7_O50' not in l]; L[k+1:k+1]=[a,b]; open(f'q{q}.txt','w').write('\n'.join(L)); print([l[60:130] for l in L[k:k+6]])
