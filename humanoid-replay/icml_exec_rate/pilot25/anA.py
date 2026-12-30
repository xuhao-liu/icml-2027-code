"""verdicts of frozen test A. usage: anA.py prefix cs k0 share log    (constants fitted on the design clips)"""
import sys,glob,torch,numpy as np
pre=sys.argv[1]; cs,k0,sh,lg=map(float,sys.argv[2:6]); F=[torch.load(f,weights_only=False) for f in sorted(glob.glob(pre+'_[0-9][0-9].pt'))]; KS,FS,LS=[F[0][x] for x in ('KS','FS','LS')]; ok=[a['J0']<.1 for a in F]; who=np.concatenate([[i]*int(o.sum()) for i,o in enumerate(ok)]); cat=lambda g:torch.cat([g(a)[o].float().detach() for a,o in zip(F,ok)]).numpy()
ST=cat(lambda a:a['step']); FP=cat(lambda a:a['fstep']); FT=FP[...,0]+cs*FP[...,1]; J=cat(lambda a:a['J0']); C_=[(k,f) for k in KS for f in FS]; me={q:cat(lambda a:a['rec'][q]['meas']) for q in C_}; fo={q:cat(lambda a:a['rec'][q]['fore']) for q in C_}; cb={q:cat(lambda a:a['CB'][q]) for q in C_}; rg={k:cat(lambda a:a['reg'][k]) for k in F[0]['reg']}; n=len(F)
def nst(c,t):
    x=np.log(c); y=np.log(t)
    for i in range(len(c)-1):
        if x[i]>=y>=x[i+1]: return i+(x[i]-y)/(x[i]-x[i+1])
    return 0. if y>x[0] else len(c)-.5
def cells(w): return np.array([(k,f,j,nst(me[(k,f)][w].mean(0),ST[w][:,i,j].mean()),nst(fo[(k,f)][w].mean(0),FT[w][:,i,j].mean()),np.log2(J[w].mean()/FT[w][:,i,j].mean()),me[(k,f)].shape[1]-1,-np.log2(np.mean(2.**-cb[(k,f)][w][:,j,1]))) for j in range(len(LS)) for i,k in enumerate(KS) for f in FS])
law=lambda C:np.stack([np.minimum(x,C[:,6]+.5) for x in (np.minimum(C[:,0],k0)/2*C[:,5],sh*C[:,0]/2*C[:,5],lg*np.log2(1+C[:,0])*C[:,5])]); use=lambda C:(C[:,3]>0)&(C[:,3]<=C[:,6]); mae=lambda x,C:np.abs(np.minimum(x,C[:,6]+.5)-C[:,3])[use(C)].mean()
C=cells(np.arange(len(J))); u=use(C); print(pre,'clips',n,'windows',len(J),'start cm^2',round(1e4*float(J.mean()),1))
for j,l in enumerate(LS):
    print(f'damping {l:g}  bits measured/channel/closed form for spread {FS} | step measured, forecast cm^2')
    for i,k in enumerate(KS): c=C[(C[:,0]==k)&(C[:,2]==j)]; print(f'  k={k:3d}','   '.join(f'{r[3]:5.1f}/{r[4]:5.1f}/{r[7]:5.1f}' for r in c),f'| {1e4*ST[:,i,j].mean():5.1f} {1e4*FT[:,i,j].mean():5.1f}')
W=[np.flatnonzero(who==i) for i in range(n)]; rng=np.random.default_rng(0); B=[]; ig=[i for i,r in enumerate(C) if r[1]==1. and r[2]==1 and r[0] in (2,16)]
for _ in range(2000):
    w=np.concatenate([W[i] for i in rng.integers(0,n,n)]); c=cells(w); L=[mae(x,c) for x in law(c)]; q={k:rg[k][w].mean(0)[-1].min()-ST[w][:,KS.index(k)].mean(0)[1] for k in (4,8,16,32)}; B.append([mae(c[:,4],c)]+L+[c[ig[1],3]-c[ig[0],3]]+[q[k] for k in (4,8,16,32)])
B=np.array(B); m0=mae(C[:,4],C); L0=[mae(x,C) for x in law(C)]; b=int(np.argmin(L0)); r=np.corrcoef(np.minimum(C[:,4],C[:,6]+.5)[u],C[u,3])[0,1]; P=lambda v:'PASS' if v else 'FAIL'
print(f'cells used {u.sum()} of {len(C)}'); print(f'A1 {P(m0<=1)} channel mean |error| {m0:.2f} doublings (limit 1.00) [{np.quantile(B[:,0],.025):.2f},{np.quantile(B[:,0],.975):.2f}] worst {np.abs(np.minimum(C[:,4],C[:,6]+.5)-C[:,3])[u].max():.2f}'); print(f'A2 {P(r>=.9)} correlation {r:.3f} (limit 0.90)')
R=B[:,0]/B[:,1:4].min(1); print(f'A3 {P(np.quantile(R,.95)<=.8)} one-constant laws: fixed k0 {L0[0]:.2f}, share of k {L0[1]:.2f}, log k {L0[2]:.2f}; channel / best law {m0/min(L0):.2f}, one-sided 95% upper {np.quantile(R,.95):.2f} (limit 0.80)')
g=C[ig[1],3]-C[ig[0],3]; print(f'A4 {P(np.quantile(B[:,4],.05)>2)} growth of measured bits from k=2 to k=16: {g:.2f}, one-sided 95% lower {np.quantile(B[:,4],.05):.2f} (limit 2)')
lo=[np.quantile(B[:,5+i],.05) for i in range(4)]; print(f'A5 {P(min(lo)>0)} regression on 128 scores minus one step, cm^2, one-sided 95% lower for k=4,8,16,32:',' '.join(f'{1e4*v:.1f}' for v in lo)); print(f'reported only: closed form mean |error| {mae(C[:,7],C):.2f} doublings, correlation {np.corrcoef(np.minimum(C[:,7],C[:,6]+.5)[u],C[u,3])[0,1]:.3f}')
