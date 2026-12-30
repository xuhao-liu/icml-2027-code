"""is the channel needed? bits per CLIP: channel forecast against predictors that do not look at the channel (leave-one-clip-out): table = mean measured bits of the same cell on other clips; tableJ = the same, regressed on the clip's log start cost
usage: dan5.py prefix cs"""
import sys,glob,torch,numpy as np
pre,cs=sys.argv[1],float(sys.argv[2]); F=[torch.load(f,weights_only=False) for f in sorted(glob.glob(pre+'_[0-9][0-9].pt'))]; KS,FS,LS,Ns=[F[0][x] for x in ('KS','FS','LS','Ns')]; TOP=len(Ns)-1
def nst(c,t):
    x=np.log(c); y=np.log(t)
    for i in range(len(c)-1):
        if x[i]>=y>=x[i+1]: return i+(x[i]-y)/(x[i]-x[i+1])
    return 0. if y>x[0] else TOP+.5
M=[];P=[];J=[]
for a in F:
    o=a['J0']<.1; J.append(np.log(float(a['J0'][o].mean()))); ft=a['fstep'][...,0]+cs*a['fstep'][...,1]; me=[];fo=[]
    for i,k in enumerate(KS):
        for f in FS:
            cm=a['rec'][(k,f)]['meas'][o].float().mean(0).numpy(); cf=a['rec'][(k,f)]['fore'][o].float().detach().mean(0).numpy()
            for j in range(len(LS)): me.append(nst(cm,float(a['step'][o][:,i,j].float().mean()))); fo.append(nst(cf,float(ft[o][:,i,j].mean())))
    M.append(me); P.append(fo)
M,P,J=np.array(M),np.array(P),np.array(J); n=len(M); ok=(M>0)&(M<=TOP); TB=np.zeros_like(M); TJ=np.zeros_like(M)
for i in range(n):
    r=[j for j in range(n) if j!=i]; TB[i]=np.clip(M[r],0,TOP).mean(0); d=J[r]-J[r].mean(); b=((M[r]-M[r].mean(0))*d[:,None]).sum(0)/(d@d+.3); TJ[i]=TB[i]+b*(J[i]-J[r].mean())
print(pre,'clips',n,'cells per clip',M.shape[1],'usable',int(ok.sum()))
for nm,X in (('channel',np.clip(P,0,TOP+.5)),('table',TB),('table+start cost',TJ)):
    e=np.abs(X-M); w=[e[i][ok[i]].mean() for i in range(n)]; print(f'  {nm:18s} mean |error| {e[ok].mean():.2f} doublings, correlation {np.corrcoef(X[ok],M[ok])[0,1]:.2f}, within cells (cell means removed) {np.corrcoef((X-X.mean(0))[ok],(M-M.mean(0))[ok])[0,1]:.2f}, by clip',' '.join(f'{v:.2f}' for v in w))
print('  spread of measured bits between clips within a cell (sd)',round(float(M.std(0).mean()),2))
