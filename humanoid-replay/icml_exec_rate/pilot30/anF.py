import sys,glob,torch,numpy as np
for p in sys.argv[1:]:
    F=[torch.load(f,weights_only=False) for f in sorted(glob.glob(p+'_[0-9][0-9]_forecast.pt'))]
    if not F: continue
    ok=[a['J0']<.1 for a in F]; cat=lambda f:torch.cat([(f(a)/(a['J0'].view(-1,1) if f(a).dim()>1 else a['J0']))[o].float() for a,o in zip(F,ok)]).numpy(); t=cat(lambda a:a['fstep']).mean()
    def nst(c):
        x=np.log(c); y=np.log(t)
        for i in range(len(c)-1):
            if x[i]>=y>=x[i+1]: return i+(x[i]-y)/(x[i]-x[i+1])
        return 0. if y>x[0] else len(c)-.5
    print(p,'clips',len(F),'overlap left',round(float(torch.cat([a['ov'] for a in F]).mean()),2),'| model',{q:round(nst(cat(lambda a:a['fore'][q]).mean(0)),2) for q in ('with','none','against')},'| closed',{q:round(nst(cat(lambda a:a['closed'][q]).mean(0)),2) for q in ('with','none','against')})
