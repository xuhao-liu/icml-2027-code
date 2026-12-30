"""the theorem on the learned response of real motions: share of the reducible cost that is left after reading replays in three ways.
usage: xfig.py first m T resp lam out     (white errors b_j, as in the theorem; no simulation besides one replay per motion for the context of the response)"""
import sys; A=sys.argv; sys.argv=['x']; from edit import *; import wr; sys.argv=A
first,m,T=map(int,A[1:4]); lam=float(A[5]); Q=other(os.environ['SRC'],first,m,T); Q=ema(Q) if HG else Q; E=Editor(Q,A[4]); W,G=E.W,E.G; clip=torch.arange(m,device=D); O=[]; g=torch.Generator().manual_seed(0); DD=torch.float64
QS=[1,2,3,4,5,7,9,13,17,25,33,49,65]; NS=[int(v) for v in np.unique(np.round(40*np.arange(1,103)))]
def ranked(mv,draws=48,itmax=100):
    """mv: variances of the correction in its eigenbasis. returns share left after 40, 80, .. replays for the best of several rank-based searches that know mv"""
    k=mv>1e-6*mv[0]; mv=mv[k].float(); d=len(mv); zs=torch.randn(draws,d,generator=g)*mv.sqrt(); D0=zs.square().sum(1); best=None; res={}
    for s in (.05,.1,.2,.4,.7,1.):
        for el in (8,20):   # cross-entropy, 40 candidates, one of them the mean
            mu=torch.zeros(draws,d); sd=(s*mv.sqrt()).expand(draws,-1).clone(); fl=.1*sd; c=[]
            for it in range(itmax):
                X=mu[:,None]+sd[:,None]*torch.randn(draws,40,d,generator=g); X[:,0]=mu; f=(X-zs[:,None]).square().sum(2); ix=f.topk(el,1,largest=False).indices; e=torch.gather(X,1,ix[:,:,None].expand(-1,-1,d)); mu=e.mean(1); sd=torch.maximum(e.std(1,unbiased=False),fl); c.append(float(((mu-zs).square().sum(1)).mean()/D0.mean()))
            res[('cem',s,el)]=c
    for s in (.02,.05,.1,.2): # accept a step if it is better, one-fifth rule
        x=torch.zeros(draws,d); f=D0.clone(); st=torch.full((draws,),s); c=[]
        for t in range(40*itmax):
            y=x+st[:,None]*mv.sqrt()*torch.randn(draws,d,generator=g); fy=(y-zs).square().sum(1); a=fy<f; x=torch.where(a[:,None],y,x); f=torch.where(a,fy,f); st=st*torch.where(a,1.5,1.5**-.25)
            if t%40==39: c.append(float(f.mean()/D0.mean()))
        res[('hill',s)]=c
    a=np.array(list(res.values())); i=a.min(0); return i.tolist(),{str(k):v[::10] for k,v in res.items()}
with torch.no_grad():
    R=E.sims(clip,torch.zeros(m,G,35,device=D),5); e,o,c=E.lin(R,clip[:,None].expand(-1,W),1,E.h); c=dict(c); c['bw']=c['bw'].mean(1)
    for i in range(m):
        t0=time.time(); ix=clip[i:i+1]; A_=E.response({k:v[ix] for k,v in c.items()},ix)[0]; J,Of=wr.jac(A_,E.h[i],c['sat'][i],G,E.g); h=E.h[i]; Rh=torch.stack((torch.stack((h[:,0],h[:,1]),-1),torch.stack((-h[:,1],h[:,0]),-1)),1); P=torch.zeros(10,14,3,2,device=D); P[:,:,0,0]=SQ[...,0]; P[:,:,1,1]=SQ[...,1]; PO=torch.einsum('ia,wab->wib',P.view(420,2),Rh); Jg=(J+PO@Of).to(DD); n=G*35
        use=[k for k in range(n) if float(Jg[:,:,k].abs().max())>0]; Jg=Jg[:,:,use]; n=len(use)
        F=Jg.flatten(0,1); H=F.T@F+lam*torch.eye(n,dtype=DD); L_=torch.linalg.cholesky(H); B=torch.linalg.solve_triangular(L_,F.T,upper=False).T.view(W,420,n); S=torch.linalg.eigvalsh(B@B.transpose(1,2)).flip(1).clamp(min=0); R0=float(S.sum()); tail=[float(S[:,r:].sum())/R0 for r in range(0,65)]
        Om=torch.randn(n,max(QS),generator=g,dtype=DD); Y=B@Om; sc=[]
        for q in QS: q_=torch.linalg.qr(Y[:,:,:q])[0]; sc.append(1-float((q_.transpose(1,2)@B).square().sum())/R0)
        mv=torch.linalg.eigvalsh(torch.einsum('wia,wib->ab',B,B)).flip(0).clamp(min=0); rk,all_=ranked(mv); O.append(dict(R0=R0,n=n,tail=tail,sc=sc,rk=rk,all=all_)); print(i,'n',n,'R0',round(R0,1),'tail 1,2,4,8',[round(tail[r],3) for r in (1,2,4,8)],'scored',dict(zip(QS,[round(v,3) for v in sc])),'ranked 160,640,2560',[round(rk[j],3) for j in (3,15,63)],'bound',[round(2**(-2*N/R0),3) for N in (160,640,2560)],f'{time.time()-t0:.0f} s',flush=True)
        json.dump(dict(QS=QS,rows=O),open(A[6],'w'))
print('JOB_OK')
