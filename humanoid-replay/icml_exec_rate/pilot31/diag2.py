"""the training set-up of the response (8 s pieces, no feedback, all knots perturbed) repeated on other clips: held-out explained share, and the same numbers through wr.sim/wr.winerr with the feedback off"""
from wr import *
from jd import errs,feat8; from jt import runv
from dim_src import other
first,B,T=map(int,sys.argv[1:4]); HG=os.environ.get('TRK')=='h'
if HG:
    from hg import HTTC,ema
    TTC=HTTC
Q=other(os.environ['SRC'],first,B,T); Q=ema(Q) if HG else Q; rp=JR(sys.argv[4]); N=40; G=T//KN+6; o=TTC(B*N); o1=TTC(B); mid=torch.arange(B,device=D).repeat_interleave(N); gen=torch.Generator(device=D).manual_seed(1)
W=len(range(0,T-41,20)); h=head(Q[:,20*torch.arange(W,device=D)])
for s in map(float,sys.argv[5:]):
    Z=s*torch.randn(B,N,G,35,device=D,generator=gen); Z[:,0]=0.; V=Z*SC_; cmd,ref=o.window(Q,mid,torch.zeros_like(mid),T+LA,V.flatten(0,1)); _,_,X,XV=runv(o,cmd,ref,T-1); r=[]; rc=[]; em=[]
    for t in range(20,T-41,20):
        hh=head(Q[:,t]); e=errs(o,X,ref,cmd,hh.repeat_interleave(N,0),t).view(B,N,420); qs,vs=X.view(B,N,-1,36)[:,0,t-1],XV.view(B,N,-1,35)[:,0,t-1]; A=rp(ctx(o1,Q,torch.zeros(B,G,35,device=D),torch.arange(B,device=D),torch.full((B,),t,device=D),qs,vs)); z=rotxy(feat8(Z,t//KN),hh).flatten(2); p=z@A; x=e-e.mean(1,keepdim=True); p=p-p.mean(1,keepdim=True); r.append(((x-p).square().sum((1,2)),x.square().sum((1,2)),(x*p).sum((1,2)),p.square().sum((1,2)))); em.append(e)
    a=[torch.stack([v[i] for v in r],1) for i in range(4)]; print(f'training set-up, scale {s}: explained share {float(1-a[0].sum()/a[1].sum()):.3f} median window {float((1-a[0]/a[1]).median()):.3f} by clip',[round(float(1-x/y),3) for x,y in zip(a[0].sum(1),a[1].sum(1))],'slope',round(float(a[2].sum()/a[3].sum()),2),'by window',[round(float(v),2) for v in (1-a[0].sum(0)/a[1].sum(0))],flush=True)
    R=sim(o,Q,mid,V.flatten(0,1),1e-9,0.,1,noise=0.); e2,ok=winerr(R['E'],R['off'],h[mid]); e2=(e2*SQ).view(B,N,W,420); e1=torch.stack(em,2); u=R['U'].view(B,N,G,35)[:,:,2*torch.arange(W,device=D),:2]; ur=torch.stack((h[:,None,:,0]*u[...,0]+h[:,None,:,1]*u[...,1],-h[:,None,:,1]*u[...,0]+h[:,None,:,0]*u[...,1]),-1); w=torch.zeros(10,14,3,2,device=D); w[:,:,0,0]=SQ[...,0]; w[:,:,1,1]=SQ[...,1]; e3=e2+torch.einsum('bnwa,ia->bnwi',ur,w.view(420,2)); d=(e3[:,:,1:]-e1); print('   same errors from sim/winerr: rel. difference',float(d.square().sum()/e1.square().sum()),flush=True)
    c=pick(R,torch.arange(B,device=D)*N); AA=rp(ctxs(TTC(B*W) if s==float(sys.argv[5]) else o1b,Q,c,W)) if False else None
    k=2*torch.arange(W,device=D); c=pick(R,torch.arange(B,device=D)*N); o1b=TTC(B*W); AA=rp(ctxs(o1b,Q,c,W)).view(B,W,280,420)
    for i in range(2):
        for gg in (0.,.8):
            J,O=jac(AA[i],h[i],torch.ones(T//KN+2,2,device=D),G,gg); pj=torch.einsum('wij,nj->nwi',J,Z[i].flatten(1)); zz=torch.stack([rotxy(feat8(Z[i:i+1],2*j),h[i:i+1,j]).flatten(2)[0] for j in range(W)],1); pd=torch.einsum('nwk,wki->nwi',zz,AA[i])-torch.einsum('nwa,ia->nwi',ur[i],w.view(420,2)); y=e2[i]-e2[i].mean(0); c_=lambda x:x-x.mean(0); q=lambda p:round(float(1-(y-c_(p)).square().sum()/y.square().sum()),3)
            po=torch.einsum('wij,nj->nwi',O,Z[i].flatten(1)); of=R['off'].view(B,N,-1,2)[i][:,k]; of=of-of.mean(0); po=po-po.mean(0); print('clip',i,'feedback in the model',gg,'jac vs direct rel diff',float((pj-pd).square().sum()/pd.square().sum()),'explained by jac',q(pj),'direct',q(pd),'offsets explained',[round(float(1-(of[:,j]-po[:,j]).square().sum()/of[:,j].square().sum()),2) for j in range(1,W)],flush=True)
print('JOB_OK')