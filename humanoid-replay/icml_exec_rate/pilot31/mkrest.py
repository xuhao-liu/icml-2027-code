import itertools
G='SRC=../lafan_g1_20261227/g1m.npz'; H='SRC=../lafan_g1_20261227/htb.npz RP=16'
PL={4:'load=4.8,fric=0.53,kp=0.97,kd=1.17,arm=1.11,com=-0.013,lat=2',5:'load=1.5,fric=0.88,kp=0.98,kd=0.84,arm=1.28,com=-0.008,lat=1',6:'load=0.4,fric=0.51,kp=0.86,kd=1.13,arm=1.43,com=0.015,lat=3'}
AR='vec J1 J2 J4 J8 R4 off s64:nd=3,sg=1,rho=1 s64:nd=8,sg=1,rho=1 s64:nd=3,sg=.3,rho=1'; AR2='vec a64:nd=3,sg=1,rho=1 a64:nd=8,sg=1,rho=1 a64:nd=3,sg=.3,rho=1 a64:nd=8,sg=1,rho=.3 a64:nd=3,sg=1,rho=.3 a64:nd=3,sg=.3,rho=.3 a16:nd=3,sg=1,rho=1'
for g,x,p,n in ((3,'','','r2'),(2,'_h','TRK=h ','r2h')):
    L=[f'{p}{G} i7a{x}.log info_anti.py 0 43 1000 i7a{x} {n}_ref.pt 1 {AR}',f'{p}{G} i7b{x}.log info_anti.py 0 43 1000 i7b{x} {n}_ref.pt 1 {AR2}',f'{p}{G} i7c{x}.log info_fix.py 0 43 1000 i7c{x} {n}_ref.pt 1 {AR}',
       f'{p}{H} AB=1 e1_one{x}.log one.py 0 60 1500 e1_one{x} {n}_c2.pt "1 1,2,4,10" mb=1,irl=1,wg=3,r=.5,lam=.003 mb=1,irl=1,wg=3,r=.5,lam=.03',
       f'{p}{H} AB=1 e1_one2{x}.log one.py 0 60 1500 e1_one{x} {n}_c2.pt "2 1,2,4,10" mb=1,irl=1,wg=3,r=.5,lam=.003 mb=1,irl=1,wg=3,r=.5,lam=.03']
    for i,P in PL.items():
        for it in ('1 7','2 3','3 2'): L.append(f'{p}{H} PLANT={P} AB=6 e2_P{i}_{it[0]}{x}.log wcem2.py 0 60 1500 e2_P{i}{x} {n}_c2.pt "{it}" '+' '.join(f'el=w,s={s},nd={nd}' for s,nd in itertools.product(('.1','.2','.4'),(40,10))))
    open(f'rest_{g}.txt','w').write('\n'.join(L)+'\n')
