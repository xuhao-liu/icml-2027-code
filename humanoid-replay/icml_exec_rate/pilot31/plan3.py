B='mb=1,irl=1,wg=3,r=.5,upd=3,cj=1,chk=8,nb=4'; S3='mb=1,irl=1,wg=3,r=.5,upd=3,cj=1,chk=8,nb=4,lam=.003/.03/.3'
for q in '23':
    h=q=='2'; P='TRK=h ' if h else ''; X='_h' if h else ''; M='r2h_c2.pt' if h else 'r2_c2.pt'; C='r2ch_1000_0.3.pt' if h else 'r2cm_1000_0.3.pt'; O=f'{P}SRC=../lafan_g1_20261227/lafB.npz RP=16 AB=1 M0=2 '; T=f'{P}SRC=../lafan_g1_20261227/htb.npz RP=16 AB=1 M0=2 '
    new=[O+f'd6_O50{X}.log edit6.py 0 40 1500 d6_O{X} {M} "24 1 2" {B},lam=.003,up=4,dn=.25,mn=1,rf=8,kp=.5 {B},lam=.003,up=1,rf=8,kp=.5 {B},lam=.003,up=4,dn=.25,mn=1 {B},lam=.003,up=4',
     T+f'c3_a{X}.log edit5.py 0 60 1500 c3_F{X} {M} "3 3 2" {S3},up=1 {S3},up=4',
     T+f'c3_b{X}.log edit5.py 0 60 1500 c3_ilc{X} {C} "9 1 2" {B},lam=.003,up=1,upd=0',
     f'{P}SRC=../lafan_g1_20261227/g1m.npz c3_i{X}.log info_mask.py 0 43 1000 c3_i{X} {C} 1 vec J1 J2 J4 J8 R4 off s64:nd=3,sg=1,rho=1 s64:nd=8,sg=1,rho=1 s16:nd=3,sg=1,rho=1 S64:nd=8,sg=1,rho=.3',
     T+f'c3_c{X}.log edit5.py 0 60 1500 c3_F{X} {M} "8 3 2" {S3},up=1 {S3},up=4',
     T+f'c3_d{X}.log edit5.py 0 60 1500 c3_ilc{X} {C} "24 1 2" {B},lam=.003,up=1,upd=0']
    L=open(f'q{q}.txt').read().split('\n'); last=[l for l in open(f'q{q}.done') if ' start ' in l][-1].split(' start ',1)[1].strip(); i=max(k for k,l in enumerate(L) if l.strip()==last); tail=[l for l in L[i+1:] if l.strip() and 'd6_O50' not in l]
    open(f'q{q}.txt','w').write('\n'.join(L[:i+1]+new+tail)+'\n'); print(q,i,len(new),len(tail)); print('\n'.join(l[:120] for l in tail))
