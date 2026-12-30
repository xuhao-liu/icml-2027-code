import sys,glob,torch,numpy as np
pre=sys.argv[1]; F=[torch.load(f,weights_only=False) for f in sorted(glob.glob(pre+'_[0-9][0-9].pt'))]; KS,FS,LS,Ns=[F[0][x] for x in ('KS','FS','LS','Ns')]; ok=[a['J0']<.1 for a in F]; cat=lambda g:torch.cat([g(a)[o].float() for a,o in zip(F,ok)]); J=cat(lambda a:a['J0']); print('clips',len(F),'windows',len(J),'start cm^2',round(1e4*float(J.mean()),1))
def nst(c,t):
    """log2 of the number of draws whose mean best cost reaches t (log-linear between powers of two, last slope beyond, flagged)"""
    x=np.log(c); y=np.log(t)
    for i in range(len(c)-1):
        if x[i]>=y>=x[i+1]: return i+(x[i]-y)/(x[i]-x[i+1]),''
    if y>x[0]: return 0.,'<'
    return len(c)-1+(x[-1]-y)/max(x[-2]-x[-1],1e-4),'>'
for i,k in enumerate(KS):
    st=cat(lambda a:a['step'][:,i]).mean(0); fs=cat(lambda a:a['fstep'][:,i]).mean(0); j=0; print(f'k={k:3d} step measured',' '.join(f'{1e4*v:6.1f}' for v in st.tolist()),'| forecast',' '.join(f'{1e4*v:6.1f}' for v in fs.tolist()))
    for f in FS:
        me=cat(lambda a:a['rec'][(k,f)]['meas']).mean(0).numpy(); fo=cat(lambda a:a['rec'][(k,f)]['fore']).mean(0).numpy(); a,b=nst(me,float(st[j])),nst(fo,float(fs[j])); c=nst(fo,float(st[j])); print(f'     f={f:4.2f} search',' '.join(f'{1e4*v:6.1f}' for v in me),f'| bits {a[1]}{a[0]:.1f} forecast {b[1]}{b[0]:.1f} (with measured step {c[1]}{c[0]:.1f}) | fore/meas',' '.join(f'{v:.2f}' for v in fo/me))
