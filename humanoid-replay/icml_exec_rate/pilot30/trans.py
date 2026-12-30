"""what do the measured curves of T say about R, against the forecasts of R? whole set (level, contrast, value) and clip by clip"""
import glob,torch,numpy as np
exec(open('curve.py').read().split("FIRST=dict")[0].replace('import warnings;','import warnings;')); s=open('filebs.py').read(); exec(s[s.index('def nst'):s.index('for p,first')]); AR=['with','none','against']
def load(p):
    F=[torch.load(f,weights_only=False) for f in sorted(glob.glob(p+'_[0-9][0-9].pt'))]; ok=[a['J0']<.1 for a in F]; who=np.concatenate([[i]*int(o.sum()) for i,o in enumerate(ok)]); g=lambda s:np.stack([torch.cat([(a[s][q]/a['J0'][:,None])[o].detach().float() for a,o in zip(F,ok)]).numpy() for q in AR]); return F,who,g,torch.cat([(a['step']/a['J0'])[o].float() for a,o in zip(F,ok)]).numpy()
for t,r in(('T','R'),('Th','Rh')):
    _,_,gT,_=load(t); F,who,g,G=load(r); MT=gT('meas').mean(1); M=g('meas'); P={'T measured':np.broadcast_to(MT[:,None],M.shape),'original':g('fore0'),'recalibrated':g('fore'),'bound':g('closed')}; U,gf=np.unique(nm[72:96],return_inverse=True); W=[np.flatnonzero(who==i) for i in range(24)]; R=np.random.default_rng(0); IX=[[i for f in R.integers(0,len(U),len(U)) for i in R.choice(np.flatnonzero(gf==f),int((gf==f).sum()))] for _ in range(1000)]
    def st(p,cl):
        w=np.concatenate([W[i] for i in cl]); d=np.log(p[:,w].mean(1))-np.log(M[:,w].mean(1)); v=np.mean([abs(nst(p[a][w].mean(0),G[w].mean())-nst(M[a][w].mean(0),G[w].mean())) for a in range(3)])
        c=[np.log(p[:,W[i]].mean(1))-np.log(M[:,W[i]].mean(1)) for i in cl if len(W[i])>=5]; return v,100*abs(d).mean(),100*abs(d-d.mean(0)).mean(),100*np.mean([abs(x).mean() for x in c]),100*np.mean([abs(x-x.mean(0)).mean() for x in c])
    S={k:(st(p,range(24)),np.array([st(p,i) for i in IX])) for k,p in P.items()}; print(r,'value | level | contrast | clip level | clip contrast')
    for k,(a,b) in S.items(): print('  %-13s'%k,' | '.join('%.2f [%.2f, %.2f]'%(x,*np.quantile(b[:,j],(.05,.95))) for j,x in enumerate(a)))
    for k in('recalibrated','bound'): b=S[k][1]-S['T measured'][1]; print('   %s minus T'%k,' | '.join('%.2f [%.2f, %.2f]'%(S[k][0][j]-S['T measured'][0][j],*np.quantile(b[:,j],(.05,.95))) for j in range(5)))
    cm=np.array([[np.log(p[a][W[i]].mean(0)[[0,4,8,12]]) for a in range(3)] for p in(M,P['recalibrated'],P['bound']) for i in range(24) if len(W[i])>=5]).reshape(3,-1,3,4); print('   correlation over clips of ln F at N=1,16,256,4096: recalibrated',np.round([np.mean([np.corrcoef(cm[0][:,a,j],cm[1][:,a,j])[0,1] for a in range(3)]) for j in range(4)],2),'bound',np.round([np.mean([np.corrcoef(cm[0][:,a,j],cm[2][:,a,j])[0,1] for a in range(3)]) for j in range(4)],2))
