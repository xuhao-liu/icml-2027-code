"""design look: every window weighted by 1/start cost. usage: gn.py PRE GPRE|- (pilot28 files) or gn.py d (pilot29 files)"""
import sys,os,torch,numpy as np
def nst(c,t):
    x=np.log(c); y=np.log(t)
    for i in range(len(c)-1):
        if x[i]>=y>=x[i+1]: return i+(x[i]-y)/(x[i]-x[i+1])
    return 0. if y>x[0] else len(c)-.5
R=[]; p='../pilot28/'
for i in range(12):
    if len(sys.argv)>2:
        f=f'{p}{sys.argv[1]}_{i:02d}.pt'
        if not os.path.exists(f): continue
        a=torch.load(f,weights_only=False); q=f'{p}{sys.argv[2]}_{i:02d}_forecast.pt'; g=a.get('GF') or (torch.load(q,weights_only=False)['GF'] if os.path.exists(q) else None)
        if g: R.append(dict(J0=a['J0'],step=a['step2'],meas=a['meas2'],fore={k:v['fore2'] for k,v in g.items()},fs={k:v['step2'] for k,v in g.items()}))
    else:
        f=f'{sys.argv[1]}_{i:02d}.pt'
        if os.path.exists(f):
            a=torch.load(f,weights_only=False)
            for j,k in enumerate(a['KS']): R.append(dict(J0=a['J0'],step=a['step'][:,j],meas=[a['meas'][(k,t)] for t in a['TAU']],fore={(.3,0.,k):[a['fore'][(k,t)] for t in a['TAU']]},fs={(.3,0.,k):a['fstep'][:,j]}))
def show(R,ks,wt):
    ok=[a['J0']<.1 for a in R]; c=lambda f:torch.cat([(f(a)/(a['J0'].view(-1,*[1]*(f(a).dim()-1)) if wt else 1))[o].float() for a,o in zip(R,ok)]).numpy(); ST=c(lambda a:a['step']).mean(); n=5; M=np.array([nst(c(lambda a:a['meas'][q]).mean(0),ST) for q in range(n)]); d=lambda x:x-x.mean(); print('normalised' if wt else 'raw','measured',np.round(M,2),'eta',round(float(ST/(1 if wt else c(lambda a:a['J0']).mean())),2),'law of k and eta: centred error',round(float(np.abs(d(M)).mean()),2))
    for k in ks: F=np.array([nst(c(lambda a:a['fore'][k][q]).mean(0),ST) for q in range(n)]); F2=np.array([nst(c(lambda a:a['fore'][k][q]).mean(0),c(lambda a:a['fs'][k]).mean()) for q in range(n)]); print('  ',k,np.round(F,2),f'centred error {np.abs(d(F)-d(M)).mean():.2f} abs {np.abs(F-M).mean():.2f} slope {(d(F)*d(M)).sum()/(d(F)**2).sum():.2f} corr {np.corrcoef(F,M)[0,1]:.2f} | forecast target: abs {np.abs(F2-M).mean():.2f} centred {np.abs(d(F2)-d(M)).mean():.2f}')
for wt in (0,1):
    if len(sys.argv)>2: show(R,[(0.,0.),(0.,.5),(.3,0.),(.3,.5),(.3,1.),(.6,.5),(.6,.8),(.6,1.)],wt)
    else:
        for k in (4,8): S=[a for a in R if list(a['fore'])[0][2]==k]; show(S,[(.3,0.,k)],wt)
