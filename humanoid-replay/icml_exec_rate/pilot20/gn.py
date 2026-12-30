"""use the whole error trajectory of a rollout, not only its cost.
fit: mean response A (error of 14 points at 10 times, heading frame) to a command edit, pooled over training windows. usage: gn.py fit out batches [seed]"""
import os; from sh import *
SUB=list(range(3,40,4)); WT=torch.full((10,),4/40,device=D); WT[-1]+=4/40; WV=(WT[:,None,None].expand(10,14,3)/14).flatten() # cost = sum WV*e^2
def resid(w,o,ref,X):
    """[n*N] worlds -> error vectors in the heading frame [m*W,N,420]"""
    n=len(X); i=torch.tensor(SUB,device=D); a=X[:,i].reshape(-1,36); b=ref[:,i+1].reshape(-1,36); e=(o.pts(a)-o.pts(b)).view(n,10,14,3).clamp(-1,1); h=w.h.repeat_interleave(w.N,0); hx,hy=h[:,0].view(-1,1,1),h[:,1].view(-1,1,1); r=e.clone(); r[...,0]=hx*e[...,0]+hy*e[...,1]; r[...,1]=-hy*e[...,0]+hx*e[...,1]; return r.view(w.m*w.W,w.N,420)
def runx(w,U,dz):
    """as Win.run but also returns the error vectors"""
    s=w; V=U[s.mw[:,None],s.kn][:,None]+dz; F_=V.flatten(0,1); cmd,ref=s.o.window(s.Q,s.mid,s.T0,s.H+LA,torch.cat((F_,F_[:,-1:]),1)); S=s.S
    if S is not None: S['qp']=S['qp'].clone(); S['qp'][s.left,:2]=ref[:,0,:2]
    c,K,X=s.o.run(cmd,ref,s.H,S,s.left if S is not None else None,None if S is None else s.first,keep=s.E); s.S=K; return c.view(s.m*s.W,s.N,s.H),resid(s,s.o,ref,X)
if __name__=='__main__' and sys.argv[1]=='fit':
    out,nb=sys.argv[2],int(sys.argv[3]); sd=int(sys.argv[4]) if len(sys.argv)>4 else 0; O,_,zz=pool(); n=zz['n']; s0=np.cumsum(n)-n; q=zz['q']; O=O[::-1]; B=10; N=40; o=TTC(B*20*N); o.g.manual_seed(sd+50); t0=time.time(); Sxx=torch.zeros(140,140,device=D,dtype=torch.double); Sxe=torch.zeros(140,420,device=D,dtype=torch.double); Hs=[]; tot=0; A=None
    for b in range(nb):
        id=O[(sd*nb+b)*B:(sd*nb+b+1)*B]; Q=torch.tensor(np.stack([q[s0[i]+j*400:s0[i]+(j+1)*400] for i,j in id]).astype('f')).to(D); w=Win(o,Q,N); U=torch.zeros(B,w.G,35,device=D); w.settle(U,3); keep=w.S; z=torch.randn(w.m*w.W,N,w.k,35,device=D,generator=o.g)*w.free[:,None]; c,E=runx(w,U,rotxy(z,w.h,True)*SC_); w.S=keep; ok=(w.t0>0)&(score_cost(c).max(1).values<.3); X=z[ok].flatten(2)[...,35:]; E=E[ok]; X=(X-X.mean(1,keepdim=True)).double(); E=(E-E.mean(1,keepdim=True)).double()*WV.double().sqrt()
        if b==nb-1: # held-out windows: explained share by the pooled response, by a window's own fit, and by both
            A=torch.linalg.solve(Sxx+1e-3*Sxx.diagonal().mean()*torch.eye(140,device=D),Sxe); r=E-X@A; print('held-out share of error-vector variance explained by the pooled response',round(1-float(r.square().sum()/E.square().sum()),3))
            tr,te=slice(0,30),slice(30,40)
            for nm,P in (('window only',torch.zeros_like(A)),('pooled + window',A)):
                for rho in (3.,10.,30.,100.,300.):
                    R=E[:,tr]-X[:,tr]@P; Kx=X[:,tr]@X[:,tr].transpose(1,2)+rho*torch.eye(30,device=D); dA=X[:,tr].transpose(1,2)@torch.linalg.solve(Kx,R); e=E[:,te]-X[:,te]@(P+dA); print(f'   {nm}, 30 draws, ridge {rho:g}: {1-float(e.square().sum()/E[:,te].square().sum()):.3f}')
        Sxx+=torch.einsum('wna,wnb->ab',X,X); Sxe+=torch.einsum('wna,wnb->ab',X,E); tot+=len(X); print(b,tot,f's {time.time()-t0:.0f}',flush=True)
    A=torch.linalg.solve(Sxx+1e-3*Sxx.diagonal().mean()*torch.eye(140,device=D),Sxe); torch.save(dict(A=A.float().cpu(),n=tot),out); l=torch.linalg.eigvalsh(A@A.T).flip(0)*1e4; print('curvature of the pooled response (cm^2 per unit edit^2)',' '.join(f'{x:.2f}' for x in l[:16].tolist())); print('JOB_OK')
