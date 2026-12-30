"""verdict of test S. usage: anS.py prefix"""
import sys,glob,torch,numpy as np
F=[torch.load(f,weights_only=False) for f in sorted(glob.glob(sys.argv[1]+'_[0-9][0-9].pt'))]; KS,TAU=F[0]['KS'],F[0]['TAU']; ok=[a['J0']<.1 for a in F]; who=np.concatenate([[i]*int(o.sum()) for i,o in enumerate(ok)]); cat=lambda f:torch.cat([f(a)[o].float().detach() for a,o in zip(F,ok)]).numpy()
J=cat(lambda a:a['J0']); nz=lambda f:(lambda a:f(a)/a['J0'].view(-1,1)); ST=cat(nz(lambda a:a['step'])); FS=cat(nz(lambda a:a['fstep'])); DF=cat(nz(lambda a:a['diff'])); # every window is divided by its start cost: windows count equally
Q=[(k,t) for k in KS for t in TAU]; ME={q:cat(nz(lambda a:a['meas'][q])) for q in Q}; FO={q:cat(nz(lambda a:a['fore'][q])) for q in Q}; nT=len(TAU)
def nst(c,t):
    x=np.log(c); y=np.log(t)
    for i in range(len(c)-1):
        if x[i]>=y>=x[i+1]: return i+(x[i]-y)/(x[i]-x[i+1])
    return 0. if y>x[0] else len(c)-.5
def cells(w): return np.array([(nst(ME[q][w].mean(0),ST[w][:,KS.index(q[0])].mean()),nst(FO[q][w].mean(0),ST[w][:,KS.index(q[0])].mean()),nst(FO[q][w].mean(0),FS[w][:,KS.index(q[0])].mean())) for q in Q])
def stat(c):
    M,P,P2=[c[:,j].reshape(-1,nT) for j in range(3)]; d=lambda x:x-x.mean(1,keepdims=True); e=np.abs(d(P)-d(M)).mean(); law=np.abs(d(M)).mean(); return np.array([e,law,e/law,(d(M)*d(P)).sum()/(d(P)**2).sum(),np.corrcoef(d(M).ravel(),d(P).ravel())[0,1],(M[:,0]-M[:,-1]).mean(),(P[:,0]-P[:,-1]).mean(),np.abs(P-M).mean(),np.abs(P2-M).mean(),np.abs(d(P2)-d(M)).mean()])
C=cells(np.arange(len(J))); s=stat(C); W=[np.flatnonzero(who==i) for i in range(len(F))]; r=np.random.default_rng(0); B=np.array([stat(cells(np.concatenate([W[i] for i in r.integers(0,len(F),len(F))]))) for _ in range(2000)]); lo,hi=np.nanquantile(B,.05,axis=0),np.nanquantile(B,.95,axis=0); P=lambda v:'PASS' if v else 'FAIL'
print(sys.argv[1],'clips',len(F),'windows',len(J),'start cm^2',round(1e4*float(J.mean()),1),'| cost after the step as a share of the start cost: one trajectory',[round(float(v),3) for v in ST.mean(0)],'forecast',[round(float(v),3) for v in FS.mean(0)],'| score-only rival that knows the response, 24 scores',[round(float(v),3) for v in DF.mean(0)])
for i,k in enumerate(KS): print(f'  k={k}: tau',' '.join(f'{t:+.1f}: {C[i*nT+j,0]:.2f}/{C[i*nT+j,1]:.2f}' for j,t in enumerate(TAU)),'(measured/forecast bits)')
print(f'S1 {P(hi[2]<.6)} shape effect: mean |error| {s[0]:.2f} bits against {s[1]:.2f} for a law of k and eta only (hindsight constant per k); ratio {s[2]:.2f} [{lo[2]:.2f},{hi[2]:.2f}], upper must be < .60')
print(f'S2 {P(s[4]>=.9 and   .6<=s[3]<=1.6)} correlation {s[4]:.3f} (>= .90) and slope {s[3]:.2f} [{lo[3]:.2f},{hi[3]:.2f}] (between .6 and 1.6)')
print(f'S3 {P(lo[5]>2)} measured bits lost by the worst shape: {s[5]:.2f} [{lo[5]:.2f},{hi[5]:.2f}], lower must be > 2; forecast {s[6]:.2f}')
print(f'S4 {P(s[7]<=1.25)} mean absolute error of the forecast bits at the measured target {s[7]:.2f} [{lo[7]:.2f},{hi[7]:.2f}] (limit 1.25)')
print(f'reported only: with the forecast target {s[8]:.2f} (shape part {s[9]:.2f})')
