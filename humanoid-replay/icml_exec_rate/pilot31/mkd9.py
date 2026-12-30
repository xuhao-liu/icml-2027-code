S='../lafan_g1_20261227/'; C='mb=1,irl=1,wg=3,r=.5,upd=3,chk=0,js=1,kp=.5,rf=4,cf=2'
V=['up=4,dn=.25,mn=1','up=4,dn=.25,mn=1,ms=.2','up=4,dn=.25,mn=1,ms=.2,bt=10','up=4,dn=.25,mn=1,ms=.35,bt=10']
for g,x,p,net in ((3,'','','r2_c2.pt'),(2,'_h','TRK=h ','r2h_c2.pt')):
    L=[]
    for q in V:   # one setting per line, so that a set can be judged as soon as it is done
        n=V.index(q)+1; a=f'{C},lam=.003,{q}'
        L.append(f'{p}SRC={S}htb.npz RP=16 AB=1 M0=2 d9_T20_{n}{x}.log edit7.py 0 60 1500 d9_T{n}{x} {net} "9 1 2" {a}')
    for q in V:
        n=V.index(q)+1; a=f'{C},lam=.003,{q}'
        L.append(f'{p}SRC={S}lafB.npz RP=16 AB=1 M0=2 d9_O50_{n}{x}.log edit7.py 0 40 1500 d9_O{n}{x} {net} "24 1 2" {a}')
    open(f'd9_{g}.txt','w').write('\n'.join(L)+'\n')
