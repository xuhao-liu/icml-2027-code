"""prospective value of one error trajectory in bits. forecast step = residual part + cs * mismatch part (cs: ONE number per tracker, fitted here with CS=fit on design clips, else given)
usage: dan3.py prefix cs|fit"""
import sys,glob,torch,numpy as np
pre,cs=sys.argv[1:3]; F=[torch.load(f,weights_only=False) for f in sorted(glob.glob(pre+'_[0-9][0-9].pt'))]; KS,FS,LS,Ns=[F[0][x] for x in ('KS','FS','LS','Ns')]; ok=[a['J0']<.1 for a in F]; who=np.concatenate([[i]*int(o.sum()) for i,o in enumerate(ok)]); cat=lambda g:torch.cat([g(a)[o].float().detach() for a,o in zip(F,ok)]).numpy(); J=cat(lambda a:a['J0']); print('clips',len(F),'windows',len(J),'start cm^2',round(1e4*float(J.mean()),1))
ST=cat(lambda a:a['step']); FP=cat(lambda a:a['fstep']); me={(k,f):cat(lambda a:a['rec'][(k,f)]['meas']) for k in KS for f in FS}; fo={(k,f):cat(lambda a:a['rec'][(k,f)]['fore']) for k in KS for f in FS}
if cs=='fit':
    s,r,n=ST.mean(0).ravel(),FP[...,0].mean(0).ravel(),FP[...,1].mean(0).ravel(); g=np.linspace(.5,12,2301); cs=float(g[np.argmin([np.abs(np.log((r+c*n)/s)).mean() for c in g])]); print('fitted mismatch multiplier for steps',round(cs,2),'mean |log error| of the step cost',round(float(np.abs(np.log((r+cs*n)/s)).mean()),3),'(with 1:',round(float(np.abs(np.log((r+n)/s)).mean()),3),')')
cs=float(cs); FT=FP[...,0]+cs*FP[...,1]
def nst(c,t):
    x=np.log(c); y=np.log(t)
    for i in range(len(c)-1):
        if x[i]>=y>=x[i+1]: return i+(x[i]-y)/(x[i]-x[i+1])
    return 0. if y>x[0] else np.nan
def table(w,show=False):
    er=[];pt=[]
    for j,l in enumerate(LS):
        if show: print(f'damping {l:g}: measured/forecast bits for spread factor {FS} | step measured, forecast')
        for i,k in enumerate(KS):
            st,fs=ST[w][:,i,j].mean(),FT[w][:,i,j].mean(); o=[]
            for f in FS:
                a,b=nst(me[(k,f)][w].mean(0),st),nst(fo[(k,f)][w].mean(0),fs); o.append(f'{a:5.1f}/{b:5.1f}'); pt.append((j,k,f,a,b))
            if show: print(f'  k={k:3d}','  '.join(o),f'| {1e4*st:5.1f} {1e4*fs:5.1f}')
    return pt
P=table(np.arange(len(J)),True); a=np.array([p[3] for p in P]); b=np.array([p[4] for p in P]); v=~np.isnan(a)&~np.isnan(b); print(f'cells with both inside the measured range {v.sum()} of {len(P)}: mean |error| {np.abs(a-b)[v].mean():.2f} doublings, bias {(b-a)[v].mean():+.2f}, worst {np.abs(a-b)[v].max():.2f}, correlation {np.corrcoef(a[v],b[v])[0,1]:.2f}; measured inside but forecast beyond {int((~np.isnan(a)&np.isnan(b)).sum())}, both beyond {int((np.isnan(a)&np.isnan(b)).sum())}')
if 'reg' in F[0]:
    print('rival: response known, scores only, regression (ridge best in hindsight), cost cm^2 by number of scored rollouts',F[0]['RN']); 
    for k in F[0]['reg']: r=cat(lambda a:a['reg'][k]).mean(0).min(1); i=KS.index(k); print(f'  k={k:3d}',' '.join(f'{1e4*x:6.1f}' for x in r),f'| step from one trajectory {1e4*ST[:,i].mean(0).min():.1f} | best-of-N same N',' '.join(f'{1e4*me[(k,1.)].mean(0)[int(np.log2(n))]:6.1f}' for n in F[0]['RN']))
