"""linear model of a whole replay and its joint damped least squares, batched over motions and using the band + low-rank structure.
Unknown x [G,35] (units SC_, world axes). Auxiliary rows z = (Rf: cumulated run-time shift of the knots, Ro: offset at the window starts), both linear in x through the exact recursion of the feedback.
Window j sees the knots b-2..b+5 (b=2j): all coordinates of x, the horizontal ones relative to the executed knot b."""
from wr import *
KP,KN_=2,8
class Lin:
    def __init__(s,T,g):
        s.T=T; s.W=W=len(range(0,T-1,20)); s.G=G=T//KN+6; s.g=g; s.n=G*35; s.kw=2*torch.arange(W,device=D); s.NF=G+8; s.PW=torch.zeros(10,14,3,2,device=D); s.PW[:,:,0,0]=SQ[...,0]; s.PW[:,:,1,1]=SQ[...,1]; s.PW=s.PW.view(420,2)
        # local variables of window j: 8 knots x 35 of x, then 8 x 2 of Rf, then 2 of Ro -> indices into (x, Rf, Ro, dump)
        nz=2*s.NF+2*W; s.N=s.n+nz; q=s.kw[:,None]-KP+torch.arange(KN_,device=D); ok=(q>=0)&(q<G); dump=s.N
        ix=torch.where(ok[:,:,None],q[:,:,None]*35+torch.arange(35,device=D),dump).flatten(1); okf=(q>=0)&(q<s.NF); iz=torch.where(okf[:,:,None],s.n+2*q[:,:,None]+torch.arange(2,device=D),dump).flatten(1); io=(s.n+2*s.NF+2*torch.arange(W,device=D))[:,None]+torch.arange(2,device=D); s.ix=torch.cat((ix,iz,io),1); s.ok=ok; s.q=q; F=(T+3)//4; fr=5*torch.arange(W,device=D)[:,None]+torch.arange(1,11,device=D); s.ws=(fr<F).float()[:,:,None].expand(-1,-1,42).reshape(W,420)
    def heads(s,h): return torch.stack((torch.stack((h[...,0],h[...,1]),-1),torch.stack((-h[...,1],h[...,0]),-1)),-2)
    def build(s,A,h,sat):
        """A [c,W,280,420], h [c,W,2], sat [c,K,2]"""
        c,W=len(A),s.W; Rh=s.heads(h); s.Rh=Rh; A=A.view(c,W,8,35,420); Ai=torch.cat((torch.einsum('cwba,cwkbe->cwkae',Rh,A[:,:,:,:2]),A[:,:,:,2:]),3).clone()   # inputs in world axes: x_heading = Rh x
        Ai[:,0,:KP]=0.; Ar=Ai; hv=Ai[:,:,:,:2]                                                                    # knots before the motion do not exist
        tot=hv.sum(2); Ai=Ai.clone(); Ai[:,:,KP,:2]=Ai[:,:,KP,:2]-tot                                         # relative to knot b: subtract the sum at knot b
        s.Ax=Ai                                                                                             # [c,W,8,35,420] d e / d x, exact invariance built in
        s.Af=Ai[:,:,:,:2]/sc                                                                                # d e / d Rf (m)
        PO=torch.einsum('ia,cwab->cwib',s.PW,Rh); s.PO=PO                                                    # world offset -> weighted error
        # pelvis displacement at frames 10 and 20 of a window, world axes
        E=Ar.view(c,W,8,35,10,14,3)[...,:2]/SQ[...,:2]; E=E.mean(5); p10=(E[:,:,:,:,1]+E[:,:,:,:,2])/2; p20=E[:,:,:,:,4]; p=torch.stack((p10,p20),2); p=torch.einsum('cwba,cwtkjb->cwtakj',Rh,p).clone(); p[:,:,0,:,KP,:2]-=p[:,:,0,:,:5,:2].sum(3); p[:,:,1,:,KP,:2]-=p[:,:,1,:,:6,:2].sum(3) # [c,W,2,2(out),8,35]
        G,n,NF=s.G,s.n,s.NF; Rf=torch.zeros(c,NF+3,2,n,device=D); Ro=torch.zeros(c,2*W+3,2,n,device=D); rs=torch.zeros(c,2,n,device=D)
        for j in range(W):
            b=2*j
            for t,last in ((0,4),(1,5)):
                k=b+1+t; r=Ro[:,b].clone(); q0,q1=max(b-KP,0),min(b-KP+last+1,G); i0=q0-(b-KP); P=p[:,j,t]
                r[:,:,q0*35:q1*35]+=P[:,:,i0:i0+q1-q0].flatten(2); qe=min(b-KP+last+1,NF); r+=torch.einsum('caib,cibn->can',P[:,:,i0:i0+qe-q0,:2],Rf[:,q0:qe])/sc
                Ro[:,k]=r; sk=-s.g*(r+rs)
                if k-1<sat.shape[1]: sk=sk*sat[:,k-1,:,None]
                Rf[:,k+2:]+=sk[:,None]; rs=sk
        s.Z=torch.cat((Rf[:,:NF].flatten(1,2),Ro[:,s.kw].flatten(1,2)),1); return s
    def normal(s,e,o,wl,wg):
        """H [c,n,n], g [c,n] of  wl |e+Jx|^2 + wg |e+Jx+offset|^2 ; wl, wg [c] or [c,W] or [c,W,420] (every row its own weight)"""
        c,W=len(e),s.W; wl,wg=[x if x.dim()==3 else x.view(c,-1).expand(-1,W)[:,:,None].expand(-1,-1,420) for x in (wl,wg)]; Jl=torch.cat((s.Ax.flatten(2,3),s.Af.flatten(2,3),torch.zeros(c,W,2,420,device=D)),2); Jg=Jl.clone(); Jg[:,:,296:]=s.PO.transpose(2,3); H=torch.zeros(c,s.N+1,s.N+1,device=D); gg=torch.zeros(c,s.N+1,device=D)
        M=torch.zeros(c,W,298,298,device=D); v=torch.zeros(c,W,298,device=D)
        for w_,J,r in ((wl,Jl,e),(wg,Jg,e+(s.PO@o[...,None])[...,0])): Jw=J*(w_[:,:,None]*s.ws[None,:,None]); M+=Jw@J.transpose(2,3); v+=(Jw@r[...,None])[...,0]
        for j in range(W): i=s.ix[j]; H.index_put_((torch.arange(c,device=D)[:,None,None],i[None,:,None],i[None,None,:]),M[:,j],accumulate=True); gg.index_put_((torch.arange(c,device=D)[:,None],i[None]),v[:,j],accumulate=True)
        n=s.n; Hxz=H[:,:n,n:s.N]; Hzz=H[:,n:s.N,n:s.N]; Y=Hxz@s.Z; Hf=H[:,:n,:n]+Y+Y.transpose(1,2)+s.Z.transpose(1,2)@(Hzz@s.Z); return Hf,gg[:,:n]+(s.Z.transpose(1,2)@gg[:,n:s.N,None])[...,0]
    def robust(s,e,o,p,eps=.02,s0=.1):
        """row weights (s0/max(size of the point error in m, eps))^p for the start-reset and the global error: p=1 turns the squares into the mean distance that is reported"""
        c,W=len(e),s.W; w=[]
        for r in (e,e+(s.PO@o[...,None])[...,0]): x=(r.view(c,W,10,14,3)/SQ).norm(dim=-1,keepdim=True); w.append(((s0/x.clamp(min=eps))**p.view(-1,1,1,1,1)).expand(-1,-1,-1,-1,3).reshape(c,W,420))
        return w
    def solve(s,H,gg,lam,cw=None):
        """lam [c,L,G] damping per knot, cw [c,35] factor per coordinate -> x [c,L,G,35]"""
        c,L=lam.shape[:2]; X=[]; cw=torch.ones(c,35,device=D) if cw is None else cw
        for l in range(L):
            d=(lam[:,l][:,:,None]*cw[:,None]).flatten(1); B=H.clone(); B.diagonal(dim1=1,dim2=2).add_(d); C,bad=torch.linalg.cholesky_ex(B); x=-torch.cholesky_solve(gg[:,:,None],C)[...,0]
            for _ in range(2): r=gg+(H@x[...,None])[...,0]+d*x; x=x-torch.cholesky_solve(r[:,:,None],C)[...,0]
            for i in torch.nonzero(bad)[:,0].tolist(): B=H[i].double(); B.diagonal().add_(d[i]+1e-6*H[i].diagonal().max()); x[i]=-torch.cholesky_solve(gg[i].double()[:,None],torch.linalg.cholesky(B))[:,0].float()
            X.append(x.view(c,s.G,35))
        return torch.stack(X,1)
    def predict(s,X):
        """change of error vectors [c,L,W,420] and offsets [c,L,W,2] for edits X [c,L,G,35]"""
        c,L=X.shape[:2]; x=X.flatten(2); z=torch.einsum('czn,cln->clz',s.Z,x); y=torch.cat((x,z,torch.zeros(c,L,1,device=D)),2)[:,:,s.ix]; J=torch.cat((s.Ax.flatten(2,3),s.Af.flatten(2,3)),2); return torch.einsum('cwke,clwk->clwe',J,y[...,:296]),y[...,296:]
