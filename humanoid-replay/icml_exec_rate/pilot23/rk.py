"""joint steps of the learned response, judged on Rc copies with a small command dither (spread sd): errors and costs are means over the copies, so a step into a sensitive command is not kept"""
import os,sys; P_='/data/private/user8/opensource/icml_exec_rate/'; sys.path[:0]=[P_+'pilot20']; os.environ.setdefault('FAST','1')
from rj import *
def srch8(os_,Q,p,rp,lams,REF=2,block=5,wg=.2,Rc=3,sd=.1,warm=6,seed=0,xyd=0.):
    m,T,_=Q.shape; L=len(lams); w1=Win(os_[0],Q.repeat_interleave(Rc,0),1); wL=Win(os_[1],Q.repeat_interleave(L*Rc,0),1); w0=Win(os_[2],Q,1); G=w0.G; W=w0.W; n=m*W; U=torch.zeros(m,G,35,device=D); z1=torch.zeros(m*Rc*W,1,w0.k,35,device=D); zL=torch.zeros(m*L*Rc*W,1,w0.k,35,device=D); g=torch.Generator(device=D).manual_seed(seed+23); ar=torch.arange(n,device=D); am=torch.arange(m,device=D); lf=torch.where(w0.t0==0,ar,ar-1); Lm=torch.eye(1)
    def go(w,V,z,S,k):
        w.S=None if S is None else dict(S)
        for i in range(k):
            if i<k-1: w.H=20; w.run(V,z); w.H=40; continue
            S0=w.S; c,E=runx(w,V,z)
        return w.S,score_cost(c)[:,0],E[:,0]*WV.sqrt(),S0
    def dz(): d=sd*torch.randn(m,Rc,G,35,device=D,generator=g)*SC_; d[:,0]=0.; return d
    first=torch.arange(m,device=D)[:,None]*Rc*W+torch.arange(W,device=D)[None]; first=first.reshape(-1) # copy 0 of every clip
    d=dz(); S,c,E,S0=go(w1,(U[:,None]+d).flatten(0,1),z1,None,warm)
    for it in range(p):
        mean=lambda v:v.view(m,Rc,W,*v.shape[1:]).mean(1).reshape(n,*v.shape[1:]); Em,cm=mean(E),mean(c); S00=sub(S0,first); Sa=sub(S,first); q,v=S00['qp'][lf].clone(),S00['qv'][lf].clone(); f=w0.t0==0; q[f]=Q[:,0]; v[f]=0.; A=rp(ctx(os_[2],Q,U,w0.mw,w0.t0,q,v)); HH,gg=asm(A,Em,w0.h,W,G)
        if wg:
            qa=S['qp'].view(m,Rc,W,-1).mean(1).reshape(n,-1); H2,g2,_=drift(A,w0.h,W,G,U,dict(Sa,qp=torch.cat((qa[:,:3],Sa['qp'][:,3:]),1)),Q,wg); HH=HH+H2; gg=gg+g2
        if xyd: ex=torch.zeros(35,device=D); ex[:2]=xyd; HH=HH.clone(); HH.diagonal(dim1=1,dim2=2).add_(ex.repeat(G))
        X=torch.stack([solve(HH,gg,l) for l in lams],1).view(m,L,G,35); d=dz(); V=U[:,None]+X*SC_; ix=(torch.arange(m*Rc,device=D).view(m,1,Rc)*W).expand(-1,L,-1).reshape(-1); ix=(ix[:,None]+torch.arange(W,device=D)).reshape(-1); SL,cL,_,_=go(wL,(V[:,:,None]+d[:,None]).flatten(0,2),zL,sub(S,ix),REF); y=cL.view(m,L,Rc,W).mean(2); cur=cm.view(m,1,W); tot=torch.cat((cur,y),1); nb=(W+block-1)//block; j=torch.nn.functional.pad(tot,(0,nb*block-W)).view(m,L+1,nb,block).sum(3).argmin(1).repeat_interleave(block,1)[:,:W]
        allV=torch.cat((U[:,None],V),1); kj=torch.cat((j[:,:1],j.repeat_interleave(2,1)),1); kj=torch.cat((kj,kj[:,-1:].expand(m,max(0,G-kj.shape[1]))),1)[:,:G]; U=allV[am[:,None],kj,torch.arange(G,device=D)]
        if it<p-1:
            jj=(j-1).clamp(min=0); pick=(am[:,None,None]*L+jj[:,None])*Rc*W+torch.arange(Rc,device=D)[None,:,None]*W+torch.arange(W,device=D); pick=pick.reshape(-1); u=(j>0)[:,None].expand(-1,Rc,-1).reshape(-1); fx=lambda a,b:torch.where(u.view(-1,*[1]*(a.dim()-1)),b[pick],a); S={k:(fx(S[k],SL[k]) if k!='C' else {a:fx(S['C'][a],SL['C'][a]) for a in S['C']}) for k in S}; S,c,E,S0=go(w1,(U[:,None]+d).flatten(0,1),z1,S,REF)
    return U
def polish(o,Q,p,N,U0,sp,ne=None,w=1.):
    """p elite-mean passes of N rollouts per window around the given commands, spread sp"""
    m,T,_=Q.shape; w_=Win(o,Q,N); G=w_.G; U=torch.nn.functional.pad(U0[:,:G],(0,0,0,max(0,G-U0.shape[1]))).clone(); n=m*w_.W; ne=ne or max(3,round(N*9/40)); w_.settle(U,2) if N<=4 else None; sd=torch.full((n,1,w_.k,1),sp,device=D)*w_.free[:,None]
    for it in range(p):
        z=sd*torch.randn(n,N,w_.k,35,device=D,generator=o.g); z[:,0]=0.; c=w_.run(U,z*SC_); j=score_cost(c)+2e-5*(U[w_.mw[:,None],w_.kn][:,None]/SC_+z).square().mean((2,3)); i=j.topk(ne,1,largest=False).indices; v=torch.gather(z,1,i[:,:,None,None].expand(-1,-1,w_.k,35)); mu=v.mean(1); U=w_.own(U,U[w_.mw[:,None],w_.kn]+w*mu*SC_); sd=torch.maximum(v.std(1,unbiased=False),torch.tensor(.1,device=D))[:,None]*w_.free[:,None]
    return U
