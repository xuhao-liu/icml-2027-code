"""gate_verdict.py DIR : quadratic fits, R2 and forecast differences for the gate."""
import sys, numpy as np
src=open(__import__('os').path.dirname(__import__('os').path.abspath(__file__))+'/../bbob/run3.py').read()
from math import lgamma; from scipy.special import log_ndtr
n=12; q=91; J=[4,7,10]; G=.5772156649015329
a=src.index('_x=np.linspace'); b=src.index('def gpd'); c=src.index('def gm('); d=src.index('for fid in'); exec(src[a:b]); exec(src[c:d])   # the frozen forecasting functions, unchanged
ok={}
for s in(.025,.05,.1,.2):
    res=[]
    for pi in range(3):
        z=np.load(f'{sys.argv[1]}/gate_{pi}_{s}.npz'); Z,y=z['G'],z['y']; m=4*q; F=feat(Z[:m]); co=np.linalg.lstsq(F,y[:m],rcond=None)[0]; r2=1-((y[:m]-F@co)**2).sum()/(m-q)/y[:m].var(); ho=1-((y[m:]-feat(Z[m:])@co)**2).mean()/y[m:].var()
        r=np.random.default_rng([pi,3]); k=max(2,n//4); w=10**np.linspace(0,-2,n); w/=w.mean(); H=np.zeros((n,n)); H[iu]=co[n+1:]; H=H+H.T; h,V=np.linalg.eigh(H); g=V.T@co[1:n+1]; hz=np.maximum(np.abs(h),1e-3*np.abs(h).max()); x=-(g/hz); x*=min(1,1.5*np.sqrt(n)/np.linalg.norm(x)); step=V@x
        Q=np.linalg.qr(np.concatenate([step[:,None],r.standard_normal((n,n-1))],1))[0]; R=np.linalg.qr(r.standard_normal((n,n)))[0]; D=[]
        for A in(Q*np.sqrt(w),R*np.sqrt(w),Q[:,::-1]*np.sqrt(w),np.concatenate([R[:,:k]*np.sqrt(n/k),np.zeros((n,n-k))],1)):
            hh,VV=np.linalg.eigh(A.T@H@A); gg=VV.T@(A.T@co[1:n+1]); mean=co[0]+.5*hh.sum(); lw,sl=mean-law(co[0],gg,hh),mean-li(co[0],gg,hh); D.append(np.abs(sl/lw-1))
        res.append((r2,ho,np.median(D),np.max(D),np.abs(co[1:n+1]).max(),np.abs(h).max())); print(f's={s} prompt {pi}: R2 {r2:.4f} holdout {ho:.4f} |slope/law-1| median {np.median(D):.3f} max {np.max(D):.3f}; cost sd {y.std():.3f}, |g| {np.linalg.norm(g):.3f}, |h|max {np.abs(h).max():.3f}')
    good=[r for r in res if r[0]>=.95 and r[1]>=.9]; ok[s]=len(good)>=2 and np.median([r[2] for r in good])>=.10; print(f's={s}: prompts with R2>=.95 {len(good)}/3 ->','PASS' if ok[s] else 'FAIL')
print('GATE','PASS' if any(ok.values()) else 'FAIL')
