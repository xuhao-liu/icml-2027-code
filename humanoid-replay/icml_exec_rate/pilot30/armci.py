import sys,glob,torch,numpy as np
ns=[2.**j for j in range(13)]
def nst(c,t):
    x=np.log(c); y=np.log(t)
    for i in range(len(c)-1):
        if x[i]>=y>=x[i+1]: return i+(x[i]-y)/(x[i]-x[i+1])
    return 0. if y>x[0] else 12.5
for p in sys.argv[1:]:
    F=[torch.load(f,weights_only=False) for f in sorted(glob.glob(p+'_[0-9][0-9].pt'))]; ok=[a['J0']<.1 for a in F]; who=np.concatenate([[i]*int(o.sum()) for i,o in enumerate(ok)]); n=len(F); r=np.random.default_rng(0); W=[np.flatnonzero(who==i) for i in range(n)]; IX=[np.concatenate([W[i] for i in r.integers(0,n,n)]) for _ in range(4000)]
    g=lambda f:torch.cat([(f(a)/a['J0'].view(-1,1))[o] for a,o in zip(F,ok)]).float().numpy(); ST=g(lambda a:a['step'].view(len(a['J0']),-1)); 
    for q in ('with','none','against'):
        for s in ('meas','fore','closed'):
            M=g(lambda a:a[s][q]); v=nst(M.mean(0),ST.mean()); b=[nst(M[i].mean(0),ST[i].mean()) for i in IX]; print(p,q,s,round(v,2),'[%.2f,%.2f]'%tuple(np.quantile(b,(.05,.95))),'F(4096)=%.3f step=%.3f'%(M.mean(0)[-1],ST.mean()),'share at cap %.2f'%np.mean(np.array(b)>=12.5))
