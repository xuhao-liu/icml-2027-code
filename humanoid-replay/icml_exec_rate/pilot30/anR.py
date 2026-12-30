"""verdict of test R. usage: anR.py prefix"""
import sys,glob,torch,numpy as np
AR=['with','none','against']; F=[torch.load(f,weights_only=False) for f in sorted(glob.glob(sys.argv[1]+'_[0-9][0-9].pt'))]; ok=[a['J0']<.1 for a in F]; who=np.concatenate([[i]*int(o.sum()) for i,o in enumerate(ok)]); g=lambda s,q:torch.cat([(a[s][q]/a['J0'].view(-1,1))[o].float() for a,o in zip(F,ok)]).numpy(); ST=torch.cat([(a['step']/a['J0'])[o].float() for a,o in zip(F,ok)]).numpy(); X={(s,q):g(s,q) for s in ('meas','fore','fore0','closed') for q in AR}
def nst(c,t):
    x=np.log(c); y=np.log(t)
    for i in range(len(c)-1):
        if x[i]>=y>=x[i+1]: return i+(x[i]-y)/(x[i]-x[i+1])
    return 0. if y>x[0] else 12.5
def cells(w): t=ST[w].mean(); return np.array([[nst(X[s,q][w].mean(0),t) for s in ('meas','fore','fore0','closed')] for q in AR])
def stat(c): M=c[:,0]; D=lambda j:c[2,j]-c[0,j]; e=lambda j:np.abs(c[:,j]-M).mean(); rel=lambda j:abs(D(j)-D(0))/max(abs(D(0)),1e-9); return np.array([D(0),D(1),D(2),D(3),e(1),e(2),e(3),rel(1),rel(2),rel(3),e(1)-e(2)])
C=cells(np.arange(len(ST))); s=stat(C); W=[np.flatnonzero(who==i) for i in range(len(F))]; r=np.random.default_rng(0); B=np.array([stat(cells(np.concatenate([W[i] for i in r.integers(0,len(F),len(F))]))) for _ in range(2000)]); lo,hi=np.quantile(B,.05,axis=0),np.quantile(B,.95,axis=0); P=lambda v:'PASS' if v else 'FAIL'; f=lambda i:f'{s[i]:.2f} [{lo[i]:.2f},{hi[i]:.2f}]'
print(sys.argv[1],'clips',len(F),'windows',len(ST),'share of the start cost after one trajectory',round(float(ST.mean()),3))
for i,q in enumerate(AR): print(f'  {q:8s} measured {C[i,0]:.2f} | recalibrated {C[i,1]:.2f} | original {C[i,2]:.2f} | bound {C[i,3]:.2f} | F(1) {X["meas",q][:,0].mean():.3f} F(4096) {X["meas",q][:,-1].mean():.3f}')
print('R1',P(lo[0]>.5),'measured against - with',f(0),'lower > .5')
print('R2',P(hi[7]<.6),'recalibrated forecast of the difference',f(1),'relative error',f(7),'upper < .60')
print('R3',P(s[4]<=1.25),'mean absolute error, recalibrated',f(4),'limit 1.25')
print('R4',P(hi[10]<0),'error recalibrated - original',f(10),'upper < 0; original',f(5))
print('R5',P(s[6]<=1.5),'mean absolute error, bound',f(6),'limit 1.5')
print('reported only: original difference',f(2),'relative error',f(8),'; bound difference',f(3),'relative error',f(9))
