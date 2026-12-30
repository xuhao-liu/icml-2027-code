import sys,numpy as np,collections
R=[l.strip().split(',') for f in sys.argv[1:] for l in open(f)]; sn=np.array([r[3] for r in R]); X=np.array([[float(x) for x in r[5:]] for r in R]); f0,r2,mean,mn,nw,own=X[:,:6].T; B=X[:,6:].reshape(len(R),5,5); T=B[:,0]; nm=['law','gauss','slope','gpd*']; J=[4,7,10,14,17]
gt=mean[:,None]-T; E=[np.abs(np.log(np.maximum((mean[:,None]-B[:,i+1])/gt,1e-2))) for i in range(4)]; un=sn!='iso'; hi=r2>=.95
def row(n,m): print(f"{n:20s} n={m.sum():4d} "+' | '.join(f"{a} "+' '.join('%.3f'%np.nanmedian(E[i][m][:,j]) for j in range(5)) for i,a in enumerate(nm)))
print('strategies never sampled; median |ln(predicted/measured gain)| at N=2^4,7,10,14,17. gpd* sees 4q samples of the strategy itself')
for a,m in(('R2>=.95',un&hi),('R2 .8-.95',un&(r2>=.8)&(r2<.95)),('R2 <.8',un&(r2<.8)),*[(s+' R2>=.95',hi&(sn==s)) for s in('toward','random','away','subspace')]): row(a,m)
C=collections.defaultdict(dict)
for i,r in enumerate(R): C[(r[0],r[1],r[2],r[4])][r[3]]=i
def pairs(hiflag):
  for j in(2,4):
    d=[]
    for v in C.values():
        if (r2[v['iso']]>=.95)!=hiflag: continue
        for a,b in(('toward','away'),('toward','random'),('random','away')):
            i,k=v[a],v[b]; sc=(mean[v['iso']]-T[v['iso'],j]); d.append([(T[k,j]-T[i,j])/sc]+[(B[k,q,j]-B[i,q,j])/sc for q in(1,2,3,4)])
    d=np.array(d); big=np.abs(d[:,0])>.05
    print(f"same spectrum and energy, {'R2>=.95' if hiflag else 'R2<.95'}, N=2^{J[j]}: pairs {len(d)}, difference over 5% of the isotropic gain in {big.sum()}; direction right: "+' '.join(f"{a} {(np.sign(d[big,q+1])==np.sign(d[big,0])).mean():.3f}" for q,a in enumerate(nm))+' | mean |error|: '+' '.join(f"{a} {np.median(np.abs(d[:,q+1]-d[:,0])):.3f}" for q,a in enumerate(nm))+' | typical %.3f'%np.median(np.abs(d[:,0])))
pairs(True); pairs(False)
G=collections.defaultdict(list)
for i,r in enumerate(R): G[tuple(r[:3])].append(i)
for lab,flt in(('all problems',False),('only scales with R2>=.95',True)):
  for j in(2,4):
    o=collections.defaultdict(list)
    for v in G.values():
        v=np.array(v); v=v[r2[v]>=.95] if flt else v
        if len(v)==0: continue
        top=np.nanmin(T[v,j]); a0=f0[v[0]]
        if a0<=top: continue
        sc=lambda y:max((a0-y)/(a0-top),-1)
        for i,a in enumerate(nm): o[a].append(sc(T[v[np.nanargmin(B[v,i+1,j])],j]))
        o['lowest own sample*'].append(sc(T[v[np.argmin(own[v])],j])); iso=v[sn[v]=='iso']; o['best iso scale (oracle)'].append(sc(T[iso,j].min())); o['one model step'].append(sc(min(nw[v].min(),mn[v].min())))
    print(f'{lab}: 2^{J[j]} mean (median) share of the best gain: '+'  '.join(f"{a} {np.mean(x):.3f} ({np.median(x):.3f})" for a,x in o.items()),'n',len(o['law']))
