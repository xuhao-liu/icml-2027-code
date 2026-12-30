"""grid of mismatch models: mean |error| of the forecast in doublings (cells pooled over clips), step error, correlation. usage: rg.py file.pt [cs]"""
import sys,torch,numpy as np
d=torch.load(sys.argv[1],weights_only=False); O=d['OUT']; KS,FS,LS=d['KS'],d['FS'],d['LS']; ok=[a['J0']<.1 for a in O]; cat=lambda g:torch.cat([g(a)[o].float() for a,o in zip(O,ok)]).numpy()
def nst(c,t):
    x=np.log(c); y=np.log(t)
    for i in range(len(c)-1):
        if x[i]>=y>=x[i+1]: return i+(x[i]-y)/(x[i]-x[i+1])
    return 0. if y>x[0] else np.nan
ST=cat(lambda a:a['step']).mean(0); ME={kf:cat(lambda a:a['meas'][kf]).mean(0) for kf in O[0]['meas']}
for g in d['GR']:
    FT=cat(lambda a:a['q'][g]['step']).mean(0); FO={kf:cat(lambda a:a['q'][g]['fore'][kf]).mean(0) for kf in ME}; e=[];p=[];E=[]
    for j in range(len(LS)):
        for i,k in enumerate(KS):
            for f in FS:
                a,b=nst(ME[(k,f)],ST[i,j]),nst(FO[(k,f)],FT[i,j]); b2=nst(FO[(k,f)],ST[i,j])
                if a==a: b=b if b==b else len(ME[(k,f)])-.5; e.append(b-a); p.append((a,b)); E.append((b2 if b2==b2 else len(ME[(k,f)])-.5)-a)
    e=np.array(e);p=np.array(p); cv=np.array([np.log(FO[kf]/ME[kf]) for kf in ME if kf[0]>=16]); c1=np.array([np.log(FO[kf][:11]/ME[kf][:11]) for kf in ME]); print(f'follows response {g[0]:.2f} fixed linear {g[1]:.1f} | error {np.abs(e).mean():.2f} bias {e.mean():+.2f} worst {np.abs(e).max():.2f} corr {np.corrcoef(p.T)[0,1]:.3f} | with the measured step cost: {np.abs(E).mean():.2f} bias {np.mean(E):+.2f} | step log error {np.abs(np.log(FT/ST)).mean():.3f} bias {np.log(FT/ST).mean():+.3f} | curve log error by N=1,8,64,1024:',' '.join(f'{c1[:,i].mean():+.3f}' for i in (0,3,6,10)))
