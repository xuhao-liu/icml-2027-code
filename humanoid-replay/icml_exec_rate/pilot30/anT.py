"""verdict of test T. usage: anT.py prefix"""
import sys,glob,torch,numpy as np
F=[torch.load(f,weights_only=False) for f in sorted(glob.glob(sys.argv[1]+'_[0-9][0-9].pt'))]; AR=['with','none','against']; LIM=float(sys.argv[2]) if len(sys.argv)>2 else .1; ok=[a['J0']<LIM for a in F]; who=np.concatenate([[i]*int(o.sum()) for i,o in enumerate(ok)]); cat=lambda f:torch.cat([(f(a)/(a['J0'].view(-1,1) if f(a).dim()>1 else a['J0']))[o].float() for a,o in zip(F,ok)]).numpy()
ST=cat(lambda a:a['step']); FS=cat(lambda a:a['fstep']); X={(s,q):cat(lambda a:a[s][q]) for s in ('meas','fore','closed') for q in AR}
def nst(c,t):
    x=np.log(c); y=np.log(t)
    for i in range(len(c)-1):
        if x[i]>=y>=x[i+1]: return i+(x[i]-y)/(x[i]-x[i+1])
    return 0. if y>x[0] else len(c)-.5
def cells(w): t=ST[w].mean(); u=FS[w].mean(); return np.array([[nst(X['meas',q][w].mean(0),t),nst(X['fore',q][w].mean(0),t),nst(X['closed',q][w].mean(0),t),nst(X['fore',q][w].mean(0),u)] for q in AR])
def stat(c): M,P,L,P2=c.T; return np.array([M[2]-M[0],P[2]-P[0],L[2]-L[0],P2[2]-P2[0],abs((P[2]-P[0])-(M[2]-M[0])),abs((P[2]-P[0])-(M[2]-M[0]))/abs(M[2]-M[0]),np.abs(P-M).mean(),np.abs(L-M).mean(),np.abs(P2-M).mean()])
C=cells(np.arange(len(ST))); s=stat(C); W=[np.flatnonzero(who==i) for i in range(len(F))]; r=np.random.default_rng(0); B=np.array([stat(cells(np.concatenate([W[i] for i in r.integers(0,len(F),len(F))]))) for _ in range(2000)]); lo,hi=np.nanquantile(B,.05,axis=0),np.nanquantile(B,.95,axis=0); P=lambda v:'PASS' if v else 'FAIL'
print(sys.argv[1],'clips',len(F),'windows',len(ST),'share of the start cost after one trajectory: measured',round(float(ST.mean()),3),'forecast',round(float(FS.mean()),3))
for i,q in enumerate(AR): print(f'  {q:8s} measured {C[i,0]:.2f} | frozen model {C[i,1]:.2f} | theorem 1 closed form {C[i,2]:.2f} | frozen model with its own target {C[i,3]:.2f} bits')
print(f'T1 {P(lo[0]>.5)} against - with, measured {s[0]:.2f} [{lo[0]:.2f},{hi[0]:.2f}] bits, lower must be > .5; every law of dimension, power, response power or spectrum says 0')
print(f'T2 {P(hi[5]<.6)} forecast of that difference {s[1]:.2f}: relative error {s[5]:.2f} [{lo[5]:.2f},{hi[5]:.2f}], upper must be < .60')
print(f'T3 {P(s[6]<=1.25)} mean absolute error over the three arms {s[6]:.2f} [{lo[6]:.2f},{hi[6]:.2f}], limit 1.25')
print(f'reported only: closed form difference {s[2]:.2f} [{lo[2]:.2f},{hi[2]:.2f}], absolute error {s[7]:.2f}; own target difference {s[3]:.2f}, absolute error {s[8]:.2f}')
