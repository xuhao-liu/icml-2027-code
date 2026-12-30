"""pooled cells: channel forecast against one-constant laws that use the same step forecast but no response geometry
fixed-k0: bits = min(k,k0)/2 log2(start/step); share: bits = c k/2 log2(start/step); log: bits = c log2(1+k) log2(start/step). constant fitted on the design file given last (or on itself)
usage: dan6.py prefix cs [design prefix, cs]"""
import sys,glob,torch,numpy as np
def load(pre,cs):
    F=[torch.load(f,weights_only=False) for f in sorted(glob.glob(pre+'_[0-9][0-9].pt'))]; KS,FS,LS,Ns=[F[0][x] for x in ('KS','FS','LS','Ns')]; TOP=len(Ns)-1; ok=[a['J0']<.1 for a in F]; who=np.concatenate([[i]*int(o.sum()) for i,o in enumerate(ok)]); cat=lambda g:torch.cat([g(a)[o].float().detach() for a,o in zip(F,ok)]).numpy(); ST=cat(lambda a:a['step']); FP=cat(lambda a:a['fstep']); FT=FP[...,0]+cs*FP[...,1]; J=cat(lambda a:a['J0']); me={(k,f):cat(lambda a:a['rec'][(k,f)]['meas']) for k in KS for f in FS}; fo={(k,f):cat(lambda a:a['rec'][(k,f)]['fore']) for k in KS for f in FS}
    return dict(KS=KS,FS=FS,LS=LS,TOP=TOP,who=who,ST=ST,FT=FT,J=J,me=me,fo=fo,n=len(F))
def nst(c,t,TOP):
    x=np.log(c); y=np.log(t)
    for i in range(len(c)-1):
        if x[i]>=y>=x[i+1]: return i+(x[i]-y)/(x[i]-x[i+1])
    return 0. if y>x[0] else TOP+.5
def cells(d,w):
    o=[]
    for j in range(len(d['LS'])):
        for i,k in enumerate(d['KS']):
            for f in d['FS']: o.append((k,f,j,nst(d['me'][(k,f)][w].mean(0),d['ST'][w][:,i,j].mean(),d['TOP']),nst(d['fo'][(k,f)][w].mean(0),d['FT'][w][:,i,j].mean(),d['TOP']),np.log2(d['J'][w].mean()/d['FT'][w][:,i,j].mean())))
    return np.array(o)
LAW={'fixed k0':(lambda c,C:np.minimum(C[:,0],c)/2*C[:,5],np.linspace(1,60,600)),'share of k':(lambda c,C:c*C[:,0]/2*C[:,5],np.linspace(.02,6,600)),'log k':(lambda c,C:c*np.log2(1+C[:,0])*C[:,5],np.linspace(.02,6,600))}
def use(C,TOP): return (C[:,3]>0)&(C[:,3]<=TOP)
if __name__=='__main__':
    d=load(sys.argv[1],float(sys.argv[2])); g=load(sys.argv[3],float(sys.argv[4])) if len(sys.argv)>4 else d; T=d['TOP']; Cg=cells(g,np.arange(len(g['J']))); fit={}
    for n,(h,G) in LAW.items(): u=use(Cg,T); fit[n]=G[np.argmin([np.abs(np.minimum(h(c,Cg),T+.5)-Cg[:,3])[u].mean() for c in G])]
    C=cells(d,np.arange(len(d['J']))); u=use(C,T); E={'channel':np.abs(C[:,4]-C[:,3])}; E.update({n:np.abs(np.minimum(h(fit[n],C),T+.5)-C[:,3]) for n,(h,G) in LAW.items()}); rng=np.random.default_rng(0); B=[]
    for _ in range(400):
        w=np.concatenate([np.flatnonzero(d['who']==i) for i in rng.integers(0,d['n'],d['n'])]); c=cells(d,w); v=use(c,T); B.append([np.abs(c[:,4]-c[:,3])[v].mean()]+[np.abs(np.minimum(h(fit[n],c),T+.5)-c[:,3])[v].mean() for n,(h,G) in LAW.items()])
    B=np.array(B); print(sys.argv[1],'clips',d['n'],'cells used',int(u.sum()),'of',len(C))
    for i,(n,e) in enumerate(E.items()): x=C[:,4] if n=='channel' else np.minimum(LAW[n][0](fit[n],C),T+.5); r=B[:,0]/B[:,i]; print(f'  {n:10s} constant {fit.get(n,float(sys.argv[2])):.2f} mean |error| {e[u].mean():.2f} doublings [{np.quantile(B[:,i],.025):.2f},{np.quantile(B[:,i],.975):.2f}] worst {e[u].max():.2f} correlation {np.corrcoef(x[u],C[u,3])[0,1]:.2f}'+('' if n=='channel' else f' | channel / this {E["channel"][u].mean()/e[u].mean():.2f}, one-sided 95% upper {np.quantile(r,.95):.2f}'))
