import sys; exec(open('anT.py').read().split("print(sys.argv[1]")[0].replace("sys.argv[1]","P_").replace("import sys,glob","import glob") if 0 else '')
import glob,torch,numpy as np
def nst(c,t):
    x=np.log(c); y=np.log(t)
    for i in range(len(c)-1):
        if x[i]>=y>=x[i+1]: return i+(x[i]-y)/(x[i]-x[i+1])
    return 0. if y>x[0] else 12.5
AR=['with','none','against']
for a_,b_ in (('T','Um'),('Th','Uh')):
    A=[torch.load(f,weights_only=False) for f in sorted(glob.glob(a_+'_[0-9][0-9].pt'))]; B=[torch.load(f,weights_only=False) for f in sorted(glob.glob(b_+'_[0-9][0-9].pt'))]; ok=[a['J0']<.1 for a in A]; who=np.concatenate([[i]*int(o.sum()) for i,o in enumerate(ok)]); g=lambda F,s,q:torch.cat([(a[s][q]/a0['J0'].view(-1,1))[o].float() for a,a0,o in zip(F,A,ok)]).numpy(); ST=torch.cat([(a['step']/a['J0'])[o].float() for a,o in zip(A,ok)]).numpy(); M={q:g(A,'meas',q) for q in AR}; P={q:g(A,'fore',q) for q in AR}; R={q:g(B,'fore',q) for q in AR}; W=[np.flatnonzero(who==i) for i in range(len(A))]; r=np.random.default_rng(0)
    def st(w): t=ST[w].mean(); m,p,c=[np.array([nst(X[q][w].mean(0),t) for q in AR]) for X in (M,P,R)]; return abs(p-m).mean(),abs(c-m).mean(),abs((p[2]-p[0])-(m[2]-m[0]))/(m[2]-m[0]),abs((c[2]-c[0])-(m[2]-m[0]))/(m[2]-m[0])
    C=st(np.arange(len(ST))); bs=np.array([st(np.concatenate([W[i] for i in r.integers(0,len(A),len(A))])) for _ in range(2000)]); d=bs[:,1]-bs[:,0]; print(a_,np.round(C,2),'recal minus frozen',np.round(np.quantile(d,(.05,.95)),2),'recal mae',np.round(np.quantile(bs[:,1],(.05,.95)),2),'recal rel',np.round(np.quantile(bs[:,3],(.05,.95)),2))
