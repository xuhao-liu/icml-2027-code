import re
for q in '23':
    h=q=='2'; X='_h' if h else ''; bak=open(f'q{q}.bak').read().split('\n'); new=[]
    for i in (4,5,6):
        l=[x for x in bak if re.search(rf'b2_P{i}{X} ',x) and 'edit5.py' in x and '"7 1 1"' in x][0]; pre=l.split(' b2_')[0]; M='r2h_c2.pt' if h else 'r2_c2.pt'; B='mb=1,irl=1,wg=3,upd=3,chk=0'
        new.append(f'{pre} d7_P{i}{X}.log edit6.py 0 60 1500 d7_P{i}{X} {M} "7 1 1" {B},lam=.03,r=.3,up=1 {B},lam=.01,r=.3,up=1 {B},lam=.01,r=.5,up=4,dn=.25,mn=1,rf=3,kp=.5')
    L=open(f'q{q}.txt').read().split('\n'); k=[i for i,l in enumerate(L) if 'd7_O50' in l][-1]; L[k+1:k+1]=new; open(f'q{q}.txt','w').write('\n'.join(L)); print('\n'.join(new))
