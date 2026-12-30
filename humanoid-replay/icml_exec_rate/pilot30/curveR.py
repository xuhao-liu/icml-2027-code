"""error of the forecast over the whole search curve, no target needed, nothing censored. exploratory. level: mean over cells and N=2^0..2^12 of |ln Fhat - ln F|. contrast: the same after subtracting the mean over the arms of the same k (what the intervention changes); a law that ignores the intervention forecasts 0 there. usage: curve.py measured_prefix forecast_prefix[:key] ... ; bootstrap over source files, then clips"""
import warnings; warnings.filterwarnings("ignore"); import sys,glob,torch,numpy as np
z=np.load('/home/user8/borderline_run_storage/lafan_g1_20261227/lafB.npz'); n=z['n']; s0=np.cumsum(n)-n; q_=z['q']; T=1500; O=np.array([i for i in np.flatnonzero(n>=T+5) if np.abs(2*(q_[s0[i]:s0[i]+T,3]*q_[s0[i]:s0[i]+T,5]-q_[s0[i]:s0[i]+T,4]*q_[s0[i]:s0[i]+T,6])).max()<np.sin(np.pi/3)]); np.random.default_rng(11).shuffle(O); nm=z['name'][O]
FIRST=dict(S=40,Sh=40,T=56,Th=56,R=72,Rh=72)
A=sys.argv[1]; L=lambda p:[torch.load(f,weights_only=False) for f in sorted(glob.glob(p+'_[0-9][0-9].pt'))]; b_=A.split('/')[-1]; F=L(A); ok=[a['J0']<.1 for a in F]; who=np.concatenate([[i]*int(o.sum()) for i,o in enumerate(ok)]); fl=nm[FIRST[b_]:FIRST[b_]+len(F)]; U,gf=np.unique(fl,return_inverse=True)
cells=list(F[0]['meas']); kk=np.array([c[0] if isinstance(c,tuple) else 8 for c in cells]); g=lambda X,s:np.stack([torch.cat([(x[s][q]/a['J0'].view(-1,1))[o].detach().float() for x,a,o in zip(X,F,ok)]).numpy() for q in cells]) # cells, windows, N
M=g(F,'meas'); P={}
for a in sys.argv[2:]: p,_,k=a.partition(':'); P[a]=g(L(p),k or 'fore')
def cen(x): x=x.copy(); [x.__setitem__(kk==k,x[kk==k]-x[kk==k].mean(0)) for k in np.unique(kk)]; return x
def st(w): m=np.log(M[:,w].mean(1)); mc=cen(m); o=[np.abs(mc).mean()]; [o.extend([np.abs(np.log(X[:,w].mean(1))-m).mean(),np.abs(cen(np.log(X[:,w].mean(1)))-mc).mean(),(np.log(X[:,w].mean(1))-m).mean()]) for X in P.values()]; return np.array(o)
W=[np.flatnonzero(who==i) for i in range(len(F))]; r=np.random.default_rng(0); C=st(np.arange(len(who))); B=[]
for _ in range(1000): B.append(st(np.concatenate([W[i] for f in r.integers(0,len(U),len(U)) for i in r.choice(np.flatnonzero(gf==f),int((gf==f).sum()))])))
lo,hi=np.quantile(B,.05,0),np.quantile(B,.95,0); f=lambda i:f'{100*C[i]:.1f} [{100*lo[i]:.1f},{100*hi[i]:.1f}]'; print(A,'clips',len(F),'files',len(U),'windows',len(who),'x100 log units | intervention ignored: contrast',f(0))
for j,k in enumerate(P): print(f'   {k:10s} level {f(1+3*j)} contrast {f(2+3*j)} signed {f(3+3*j)}')
B=np.array(B); K=list(P); ib=K.index(next(k for k in K if k.endswith(':closed'))); im=K.index(next(k for k in K if not k.endswith(':closed') and not k.endswith('fore0'))); rt=B[:,2+3*ib]/B[:,0]; df=B[:,2+3*ib]-B[:,2+3*im]; q=lambda v:'[%.2f,%.2f]'%tuple(np.quantile(v,(.05,.95))); V=lambda c:'PASS' if c else 'FAIL'
print('R6',V(100*hi[1+3*ib]<12),'level of the bound',f(1+3*ib),'upper < 12'); print('R7',V(np.quantile(rt,.95)<.75),'contrast ratio %.2f'%(C[2+3*ib]/C[0]),q(rt),'upper < .75'); print('R8',V(np.quantile(df,.95)<0),'contrast, bound - recalibrated Monte Carlo %.1f'%(100*(C[2+3*ib]-C[2+3*im])),q(100*df),'upper < 0')
