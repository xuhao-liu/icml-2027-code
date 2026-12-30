"""tests S and T with resampling of source files, then clips"""
import glob,torch,numpy as np
exec(open('curve.py').read().split("FIRST=dict")[0].replace('import warnings;','import warnings;'))
def nst(c,t):
    x=np.log(c); y=np.log(t)
    for i in range(len(c)-1):
        if x[i]>=y>=x[i+1]: return i+(x[i]-y)/(x[i]-x[i+1])
    return 0. if y>x[0] else 12.5
for p,first in (('T',56),('Th',56),('../pilot29/S',40),('../pilot29/Sh',40)):
    F=[torch.load(f,weights_only=False) for f in sorted(glob.glob(p+'_[0-9][0-9].pt'))]; ok=[a['J0']<.1 for a in F]; who=np.concatenate([[i]*int(o.sum()) for i,o in enumerate(ok)]); cells=list(F[0]['meas']); M={q:torch.cat([(a['meas'][q]/a['J0'][:,None])[o].detach().float() for a,o in zip(F,ok)]).numpy() for q in cells}; ST=torch.cat([(a['step'].view(len(a['J0']),-1)/a['J0'][:,None])[o].detach().float() for a,o in zip(F,ok)]).numpy(); U,gf=np.unique(nm[first:first+len(F)],return_inverse=True); W=[np.flatnonzero(who==i) for i in range(len(F))]; r=np.random.default_rng(0)
    st=(lambda w:nst(M['against'][w].mean(0),ST[w].mean())-nst(M['with'][w].mean(0),ST[w].mean())) if 'with' in cells else (lambda w:np.mean([nst(M[(k,-1.)][w].mean(0),ST[w,j].mean())-nst(M[(k,1.)][w].mean(0),ST[w,j].mean()) for j,k in enumerate((4,8))]))
    b=[st(np.concatenate([W[i] for f in r.integers(0,len(U),len(U)) for i in r.choice(np.flatnonzero(gf==f),int((gf==f).sum()))])) for _ in range(2000)]; print(p,'files',len(U),'contrast %.2f [%.2f, %.2f]'%(st(np.arange(len(who))),*np.quantile(b,(.05,.95))))
