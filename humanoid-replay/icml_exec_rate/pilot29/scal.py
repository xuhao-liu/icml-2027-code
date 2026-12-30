"""test S against stronger scalar laws (one look, after the verdict). usage: scal.py prefix"""
import sys,glob,torch,numpy as np,io,contextlib
with contextlib.redirect_stdout(io.StringIO()): exec(open('anS.py').read().split("C=cells(")[0])
C=cells(np.arange(len(J))); M=C[:,0].reshape(-1,nT); P=C[:,1].reshape(-1,nT); d=lambda x:x-x.mean(1,keepdims=True); L=cat(lambda a:a['l']); w=1.
def gain(k,t): l=L[:,:k]; v=(l/l.mean(1,keepdims=True))**t; v=v/v.mean(1,keepdims=True); r=v*l; return np.log2(r.sum(1)/l.sum(1)).mean(),np.log2((r.sum(1)**2/(r**2).sum(1))).mean(),(.5*np.log2(np.maximum(r/l.mean(1,keepdims=True),1e-9))).sum(1).mean()
X=np.array([[gain(k,t) for t in TAU] for k in KS]) # total response variance, participation ratio of the spectrum, half log det
f=lambda Z:np.abs(d(M)-sum(b*d(z) for b,z in zip(np.linalg.lstsq(np.stack([d(z).ravel() for z in Z],1),d(M).ravel(),rcond=None)[0],Z))).mean()
print(sys.argv[1],'shape error in bits: spectrum forecast, nothing fitted',round(float(np.abs(d(M)-d(P)).mean()),3)); print('  law of k and eta only',round(float(np.abs(d(M)).mean()),3)); print('  + log total response variance, slope fitted in hindsight',round(float(f([X[...,0]])),3)); print('  + log participation ratio of the spectrum, slope fitted in hindsight',round(float(f([X[...,1]])),3)); print('  both, two slopes fitted',round(float(f([X[...,0],X[...,1]])),3)); print('  half log det (many-direction limit), slope 1: ',round(float(np.abs(d(M)+d(X[...,2])).mean()),3),' slope fitted',round(float(f([X[...,2]])),3)); print('  spectrum forecast with one fitted slope',round(float(f([P])),3))
W_=[np.flatnonzero(who==i) for i in range(len(F))]; r=np.random.default_rng(1); D=[]
for _ in range(1000):
    i=np.concatenate([W_[j] for j in r.integers(0,len(F),len(F))]); C=cells(i); M=C[:,0].reshape(-1,nT); P=C[:,1].reshape(-1,nT); L0=L; L=L0[i]; X=np.array([[gain(k,t) for t in TAU] for k in KS]); L=L0; D.append(np.abs(d(M)-d(P)).mean()-f([X[...,0]]))
print('  forecast minus fitted total-variance law, bootstrap over clips 5%..95%',np.round(np.quantile(D,[.05,.95]),3))
