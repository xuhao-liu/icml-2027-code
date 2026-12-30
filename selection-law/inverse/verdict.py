"""gpd1024* uses 1,024 misfits of the same proposal and is a reference, not a rival rule.
verdict.py MODE : pass/fail for the rules in PROTOCOL.md, then breakdowns without a pass line."""
import sys, glob, collections, numpy as np
mode=sys.argv[1]; L=[l.strip().split(',') for f in sorted(glob.glob(f'{mode}_[0-9]*.csv')) for l in open(f)]
key=[tuple(q[:3]) for q in L]; X=np.array([[float(z) for z in q[3:]] for q in L]); T,se=X[:,4],X[:,5]; P=np.minimum(X[:,[6,7,8,9,10,12]],60); it=X[:,11]
nm=['law','bound','gauss','slope','dim','gpd1024*']; R=(T>=6)&(T<=15); err=np.abs(P-T[:,None]); med=lambda m:np.median(err[m],0)
f=lambda a:' '.join('%s %.3f'%(n,x) for n,x in zip(nm,a))
print(f'cells {len(T)}, in range 2^6..2^15: {R.sum()}, median MC standard error {np.median(se[R]):.3f} bit, max {se[R].max():.3f}')
m=med(R); print('median |error| bits',f(m)); q95=np.quantile(err[R,0],.95); ok=lambda b:'PASS' if b else 'FAIL'
print(f'L1 {ok(m[0]<=.25 and q95<=1)} law median {m[0]:.3f} (<=.25), 95% {q95:.3f} (<=1)')
print(f'L2 {ok(min(m[2],m[3])>=3*m[0])} gauss/law {m[2]/m[0]:.1f}, slope/law {m[3]/m[0]:.1f} (both >=3)')
def pairs(kf):
    G=collections.defaultdict(list); [G[kf(i)].append(i) for i in np.flatnonzero(R)]
    return np.array([(a,b) for v in G.values() for a in v for b in v if a<b]).reshape(-1,2)
def pr(p,big=1.):
    dT=T[p[:,0]]-T[p[:,1]]; dP=P[p[:,0]]-P[p[:,1]]; b=np.abs(dT)>big; return dT,np.median(np.abs(dP-dT[:,None]),0),(np.sign(dP[b])==np.sign(dT[b])[:,None]).mean(0),b.sum()
p=pairs(lambda i:tuple(key[i])+tuple(X[i,1:4])); dT,e,d,nb=pr(p)
print(f'L3 {ok(e[0]<=.3)} same proposal, different observation: {len(p)} pairs, |difference| median {np.median(np.abs(dT)):.2f} max {np.abs(dT).max():.1f} bits; median error of the difference',f(e))
print(f'   (no pass line) direction right on {nb} pairs over 1 bit:',f(d))
p=pairs(lambda i:(key[i][0],key[i][1])+tuple(X[i,:4])); dT,e,d,nb=pr(p)
print(f'   (no pass line) same observation and scale, different prior: {len(p)} pairs, |difference| median {np.median(np.abs(dT)):.2f} max {np.abs(dT).max():.1f}; error',f(e),f'; direction on {nb}:',f(d))
lo=(T+3*np.maximum(se,.005)<P[:,1]); print('   cells below the bound by more than 3 standard errors:',lo.sum())
i=np.isfinite(it); print('   integral check: |MC - integral| median %.3f max %.3f bits, median |z| %.2f'%(np.median(np.abs(T-it)[i]),np.abs(T-it)[i].max(),np.median((np.abs(T-it)/np.maximum(se,1e-3))[i])))
lam=X[:,14]; r=np.abs(P[:,0]-it)[i&R]*np.log(2); print('   refined formula remainder*(1+lambda^2), nats: max %.2f'%(r*(1+lam[i&R]**2)).max())
for j in range(3):
    for a in sorted({q[j] for q in key}):
        m_=R&np.array([q[j]==a for q in key])
        if m_.sum(): print(f'   {a:9s} n={m_.sum():5d} median',f(med(m_)),'| 95%% law %.2f'%np.quantile(err[m_,0],.95),'| k',int(np.median(X[m_,13])))
for a in sorted(set(X[:,3])): m_=R&(X[:,3]==a); print(f'   step fraction {a:4} n={m_.sum():5d}',f(med(m_)) if m_.any() else '')
for a in sorted(set(X[:,2])): m_=R&(X[:,2]==a); print(f'   scale {a:9} n={m_.sum():5d}',f(med(m_)) if m_.any() else '')
