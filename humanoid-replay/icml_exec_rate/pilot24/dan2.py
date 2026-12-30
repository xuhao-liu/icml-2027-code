"""prospective bits: log2 N at which the forecast search curve meets the FORECAST step cost, against measured curve and MEASURED step cost"""
import sys,glob,torch,numpy as np
pre=sys.argv[1]; F=[torch.load(f,weights_only=False) for f in sorted(glob.glob(pre+'_[0-9][0-9].pt'))]; KS,FS,LS,Ns=[F[0][x] for x in ('KS','FS','LS','Ns')]; ok=[a['J0']<.1 for a in F]; cat=lambda g:torch.cat([g(a)[o].float().detach() for a,o in zip(F,ok)]); J=cat(lambda a:a['J0']); print('clips',len(F),'windows',len(J),'start cm^2',round(1e4*float(J.mean()),1))
def nst(c,t):
    x=np.log(c); y=np.log(t)
    for i in range(len(c)-1):
        if x[i]>=y>=x[i+1]: return i+(x[i]-y)/(x[i]-x[i+1])
    return 0. if y>x[0] else np.nan
for j,l in enumerate(LS):
    print(f'damping {l:g}: rows k, columns spread factor {FS}: measured bits / forecast bits (prospective) | step measured, forecast cm^2'); er=[]
    for i,k in enumerate(KS):
        st=float(cat(lambda a:a['step'][:,i,j]).mean()); fs=float(cat(lambda a:a['fstep'][:,i,j]).mean()); o=[]
        for f in FS:
            me=cat(lambda a:a['rec'][(k,f)]['meas']).mean(0).numpy(); fo=cat(lambda a:a['rec'][(k,f)]['fore']).mean(0).numpy(); a,b=nst(me,st),nst(fo,fs); o.append(f'{a:5.1f}/{b:5.1f}'); 
            if a==a and b==b and a>0: er.append(b-a)
        print(f'  k={k:3d}','  '.join(o),f'| {1e4*st:5.1f} {1e4*fs:5.1f}')
    er=np.array(er); print(f'   cells {len(er)} mean |error| {np.abs(er).mean():.2f} doublings, bias {er.mean():+.2f}, worst {np.abs(er).max():.2f}')
