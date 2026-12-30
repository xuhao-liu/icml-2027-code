import glob,torch,numpy as np
exec(open('curve.py').read().split("FIRST=dict")[0].replace('import warnings;','import warnings;'))
s=open('filebs.py').read(); exec(s[s.index('def nst'):s.index('for p,first')])
for p in('R','Rh'):
    F=[torch.load(f,weights_only=False) for f in sorted(glob.glob(p+'_[0-9][0-9].pt'))]; ok=[a['J0']<.1 for a in F]; who=np.concatenate([[i]*int(o.sum()) for i,o in enumerate(ok)]); g=lambda s,q:torch.cat([(a[s][q]/a['J0'][:,None])[o].detach().float() for a,o in zip(F,ok)]).numpy(); AR=['with','none','against']; M={(s,q):g(s,q) for s in('meas','fore','fore0','closed') for q in AR}; ST=torch.cat([(a['step']/a['J0'])[o].float() for a,o in zip(F,ok)]).numpy(); U,gf=np.unique(nm[72:72+len(F)],return_inverse=True); W=[np.flatnonzero(who==i) for i in range(len(F))]
    b=lambda w:{(s,q):nst(M[(s,q)][w].mean(0),ST[w].mean()) for s in('meas','fore','fore0','closed') for q in AR}
    def st(w): v=b(w); d=lambda s:v[(s,'against')]-v[(s,'with')]; m=lambda s:np.mean([abs(v[(s,q)]-v[('meas',q)]) for q in AR]); return [d('meas'),abs(d('fore')-d('meas'))/d('meas'),m('fore'),m('fore')-m('fore0'),m('closed')]
    r=np.random.default_rng(0); B=np.array([st(np.concatenate([W[i] for f in r.integers(0,len(U),len(U)) for i in r.choice(np.flatnonzero(gf==f),int((gf==f).sum()))])) for _ in range(1000)]); a=st(np.arange(len(who))); print(p,'files',len(U),*[f'{n} {x:.2f} [{l:.2f}, {h:.2f}]' for n,x,l,h in zip(('R1','R2','R3','R4','R5'),a,*np.quantile(B,(.05,.95),axis=0))])
    F0=[torch.load(f,weights_only=False)['time'] for f in sorted(glob.glob(p+'_[0-9][0-9]_forecast.pt'))]; import os; print('  forecast files saved before results of the same clip:',all(os.path.getmtime(f'{p}_{i:02d}_forecast.pt')<os.path.getmtime(f'{p}_{i:02d}.pt') for i in range(24)))
