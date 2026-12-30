"""proposal shapes only, clips where both the measurement and the grid exist (the grid may come from a separate dry run). usage: gs2.py PRE GPRE|-"""
import sys,glob,os,torch,numpy as np
P,G=sys.argv[1:3]
def nst(c,t):
    x=np.log(c); y=np.log(t)
    for i in range(len(c)-1):
        if x[i]>=y>=x[i+1]: return i+(x[i]-y)/(x[i]-x[i+1])
    return 0. if y>x[0] else len(c)-.5
R=[]
for i in range(12):
    f=f'{P}_{i:02d}.pt'
    if not os.path.exists(f): continue
    a=torch.load(f,weights_only=False); g=a.get('GF') or (torch.load(f'{G}_{i:02d}_forecast.pt',weights_only=False)['GF'] if os.path.exists(f'{G}_{i:02d}_forecast.pt') else None)
    if g: R.append((a,g,a['J0']<.1))
print('clips',len(R),'windows',sum(int(o.sum()) for _,_,o in R)); c=lambda f:torch.cat([f(a,g)[o].float() for a,g,o in R]).numpy(); n=len(R[0][0]['TAU']); ST=c(lambda a,g:a['step2']).mean(); M=np.array([nst(c(lambda a,g:a['meas2'][q]).mean(0),ST) for q in range(n)]); print('measured',np.round(M,2)); d=lambda x:x-x.mean()
A=[nst(c(lambda a,g:a['fore2'][q]).mean(0),c(lambda a,g:a['fstep2'][:,0]+a['CS']*a['fstep2'][:,1]).mean()) for q in range(n)]; print('old noise model + step factor',np.round(A,2),f'error {np.abs(A-M).mean():.2f} centred {np.abs(d(np.array(A))-d(M)).mean():.2f}')
for k in R[0][1]:
    FT=c(lambda a,g:g[k]['step2']).mean(); F=np.array([nst(c(lambda a,g:g[k]['fore2'][q]).mean(0),FT) for q in range(n)]); print(f'mm {k[0]:.2f} ps {k[1]:.1f}',np.round(F,2),f'error {np.abs(F-M).mean():.2f} centred {np.abs(d(F)-d(M)).mean():.2f} | step forecast/measured {FT/ST:.2f} | per clip error',' '.join(f"{np.mean([abs(nst(g[k]['fore2'][q][o].mean(0).numpy(),float(g[k]['step2'][o].mean()))-nst(a['meas2'][q][o].mean(0).numpy(),float(a['step2'][o].mean()))) for q in range(n)]):.1f}" for a,g,o in R))
print('constant for all shapes, best in hindsight: error',round(float(np.abs(M-np.median(M)).mean()),2))
print('--- forecast curves read at the measured step cost')
def line(nm,f,wt=None):
    F=np.array([nst(c(lambda a,g:f(a,g)[q]).mean(0),ST) for q in range(n)]); s=(d(F)*d(M)).sum()/(d(F)**2).sum(); lc=np.mean([np.abs(np.log(c(lambda a,g:f(a,g)[q]).mean(0)/c(lambda a,g:a['meas2'][q]).mean(0))).mean() for q in range(n)]); bi=np.mean([(np.log(c(lambda a,g:f(a,g)[q]).mean(0)/c(lambda a,g:a['meas2'][q]).mean(0)))[[0,3,6,9,12]] for q in range(n)],axis=0); pc=' '.join(f"{np.mean([abs(nst(f(a,g)[q][o].mean(0).numpy(),float(a['step2'][o].mean()))-nst(a['meas2'][q][o].mean(0).numpy(),float(a['step2'][o].mean()))) for q in range(n)]):.1f}" for a,g,o in R); print(f'{nm:22s}',np.round(F,2),f'error {np.abs(F-M).mean():.2f} centred {np.abs(d(F)-d(M)).mean():.2f} slope {s:.2f} | curve log error {lc:.3f} bias at N=1,8,64,512,4096',np.round(bi,3),'| per clip',pc)
line('old noise model',lambda a,g:a['fore2'])
for k in R[0][1]: line(f'mm {k[0]:.2f} ps {k[1]:.1f}',lambda a,g:g[k]['fore2'])
