"""is test T an intervention on the alignment only? if the mean cost is quadratic, the mean cost of one draw F(1) depends on tr(H Sigma) but not on the alignment. paired difference against - with, clip bootstrap.
usage: f1.py prefix   (T | Th)"""
import sys,glob,torch,numpy as np
F=[torch.load(f,weights_only=False) for f in sorted(glob.glob(sys.argv[1]+'_[0-9][0-9].pt'))]; ok=[a['J0']<.1 for a in F]; who=np.concatenate([[i]*int(o.sum()) for i,o in enumerate(ok)]); n=len(F)
g=lambda s,q,c=slice(None):torch.cat([(a[s][q]/a['J0'][:,None])[o] for a,o in zip(F,ok)]).float().numpy()
r=np.random.default_rng(0); W=[np.flatnonzero(who==i) for i in range(n)]; IX=[np.concatenate([W[i] for i in r.integers(0,n,n)]) for _ in range(4000)]
ci=lambda x:'%.3f [%.3f, %.3f]'%(x.mean(),*np.quantile([x[i].mean() for i in IX],(.05,.95)))
print(sys.argv[1],'clips',n,'windows',len(who), 'keys',list(F[0].keys()))
for s in ('meas','fore'):
    X={q:g(s,q) for q in ('with','none','against')}
    for j,N in ((0,1),(2,4),(4,16)): print(f'  {s} F({N}):',{q:round(float(X[q][:,j].mean()),3) for q in X},'against - with',ci(X['against'][:,j]-X['with'][:,j]),'relative',round(float(X['against'][:,j].mean()/X['with'][:,j].mean()-1),3))
