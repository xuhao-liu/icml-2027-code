import sys,glob,numpy as np,collections
def go(files,lab):
    R=[l.strip().split(',') for f in files for l in open(f)]; sn=np.array([r[3] for r in R]); X=np.array([[float(x) for x in r[5:]] for r in R]); f0,r2,mean,mn,nw,own=X[:,:6].T; B=X[:,6:].reshape(len(R),5,5); T=B[:,0]
    gt=mean[:,None]-T; E=np.array([np.abs(np.log(np.maximum((mean[:,None]-B[:,i+1])/gt,1e-2))) for i in range(4)]); un=sn!='iso'; h=un&(r2>=.95); l=un&(r2<.95)
    m=lambda i,s,j:np.nanmedian(E[i][s][:,j])
    C=collections.defaultdict(dict)
    for i,r in enumerate(R): C[(r[0],r[1],r[2],r[4])][r[3]]=i
    P={}
    for j in(2,4):
        d=[]
        for v in C.values():
            if r2[v['iso']]<.95: continue
            for a,b in(('toward','away'),('toward','random'),('random','away')):
                i,k=v[a],v[b]; sc=mean[v['iso']]-T[v['iso'],j]; d.append([(T[k,j]-T[i,j])/sc]+[(B[k,q,j]-B[i,q,j])/sc for q in(1,2,3)])
        d=np.array(d); big=np.abs(d[:,0])>.05; P[j]=([np.median(np.abs(d[:,q]-d[:,0])) for q in(1,2,3)],[(np.sign(d[big,q])==np.sign(d[big,0])).mean() for q in(1,2,3)],len(d),big.sum())
    w=[(E[0][h][:,2]<E[i][h][:,2]).mean() for i in(1,2)]
    e=P[2][0]; g=P[4][0]; p=lambda c:'PASS' if c else 'FAIL'
    print(f"== {lab}: rows {len(R)}, functions {len(set(r[0] for r in R))}, cells R2>=.95 {h.sum()}, R2<.95 {l.sum()}, nan law {np.isnan(E[0][un]).sum()}")
    print('B1',p(m(0,h,2)<=.06 and m(0,h,4)<=.10),'%.3f %.3f | gauss %.3f %.3f | slope %.3f %.3f | gpd* %.3f %.3f'%tuple(m(i,h,j) for i in range(4) for j in(2,4)))
    print('B2',p(min(w)>=.8),'closer than gauss %.3f, than slope %.3f'%tuple(w))
    print('B3',p(all(x[0]<=.5*min(x[1:]) for x in(e,g))),'2^10 law/gauss/slope %.3f %.3f %.3f | 2^17 %.3f %.3f %.3f'%(*e,*g),'pairs',P[2][2])
    print('B4',p(P[2][1][0]>=.95),'2^10 direction law/gauss/slope %.3f %.3f %.3f'%tuple(P[2][1]),'n',P[2][3])
    print('B5',p(m(0,l,2)>=3*m(0,h,2)),'%.3f vs %.3f, ratio %.1f'%(m(0,l,2),m(0,h,2),m(0,l,2)/m(0,h,2)))
A=sorted(glob.glob('T*_?.csv')); go(A,'all')
for d in('T5_','T10_','T20_'): go([f for f in A if f.startswith(d)],d)
