"""spectrum experiment: forecast against measured bits. usage: ans.py prefix [cs, recomputes the forecast step cost with another mismatch factor]"""
import sys,glob,torch,numpy as np
F=[torch.load(f,weights_only=False) for f in sorted(glob.glob(sys.argv[1]+'_[0-9][0-9].pt'))]; cs=float(sys.argv[2]) if len(sys.argv)>2 else F[0]['CS']; ok=[(a['J0']<.1) for a in F]; cat=lambda g,m:torch.cat([g(a)[o].float() for a,o in zip(F,m)]).numpy()
def nst(c,t):
    x=np.log(c); y=np.log(t)
    for i in range(len(c)-1):
        if x[i]>=y>=x[i+1]: return i+(x[i]-y)/(x[i]-x[i+1])
    return 0. if y>x[0] else len(c)-.5
def boot(T,ME,FO,ST,FT,who,n=2000):
    f=lambda w:np.array([(nst(ME[q][w].mean(0),ST[q][w].mean()),nst(FO[q][w].mean(0),FT[q][w].mean())) for q in range(len(T))]); W=[np.flatnonzero(who==i) for i in np.unique(who)]; r=np.random.default_rng(0); B=np.array([f(np.concatenate([W[i] for i in r.integers(0,len(W),len(W))])) for _ in range(n)]); return f(np.arange(len(who))),B
def show(T,p,B):
    for q,t in enumerate(T): print(f'   {t:28s} measured {p[q,0]:5.2f} [{np.quantile(B[:,q,0],.05):.2f},{np.quantile(B[:,q,0],.95):.2f}] forecast {p[q,1]:5.2f}')
    d=lambda x:x-x.mean(-1,keepdims=True); m,f=p[:,0],p[:,1]; sl=(d(m)*d(f)).sum()/(d(f)**2).sum(); bs=(d(B[...,0])*d(B[...,1])).sum(1)/(d(B[...,1])**2).sum(1); print(f'   range measured {m.max()-m.min():.2f} forecast {f.max()-f.min():.2f} | mean |error| {np.abs(m-f).mean():.2f}, after removing the common offset {np.abs(d(m)-d(f)).mean():.2f} (constant law: {np.abs(d(m)).mean():.2f}) | slope {sl:.2f} [{np.quantile(bs,.05):.2f},{np.quantile(bs,.95):.2f}] corr {np.corrcoef(m,f)[0,1]:.3f}')
J=cat(lambda a:a['J0'],ok); wa=np.concatenate([[i]*int(o.sum()) for i,o in enumerate(ok)]); nT=len(F[0]['TAU']); ST=cat(lambda a:a['step2'],ok); FT=cat(lambda a:a['fstep2'][:,0]+cs*a['fstep2'][:,1],ok); print(f"clips {len(F)} windows {len(J)} | same {F[0]['K2']} directions, same target, same spread; proposal variance ~ lambda^tau | eta measured {ST.mean()/J.mean():.2f} forecast {FT.mean()/J.mean():.2f}")
p,B=boot(F[0]['TAU'],[cat(lambda a:a['meas2'][q],ok) for q in range(nT)],[cat(lambda a:a['fore2'][q],ok) for q in range(nT)],[ST]*nT,[FT]*nT,wa); show([f'tau {t:+.2f}' for t in F[0]['TAU']],p,B)
o2=[o&a['ok'] for o,a in zip(ok,F)]; J=cat(lambda a:a['J0'],o2); wa=np.concatenate([[i]*int(o.sum()) for i,o in enumerate(o2)]); n=len(F[0]['LV']); ST=cat(lambda a:a['step'],o2); FT=cat(lambda a:a['cs2'][...,0]+cs*a['cs2'][...,1],o2); print(f"windows {len(J)} | {F[0]['k']} directions, matched forecast eta, different subspaces | eta measured {np.round(ST.mean(0)/J.mean(),2)} forecast {np.round(FT.mean(0)/J.mean(),2)}")
if len(J): p,B=boot(range(n),[cat(lambda a:a['meas'][q],o2) for q in range(n)],[cat(lambda a:a['fore'][q],o2) for q in range(n)],[ST[:,q] for q in range(n)],[FT[:,q] for q in range(n)],wa); show([f'subspace level {q}' for q in range(n)],p,B)
