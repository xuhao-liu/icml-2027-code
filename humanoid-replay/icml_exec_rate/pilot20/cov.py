"""which directions of a window's command edit carry improvement? pooled over training motions, from random rollouts around a given command
gradient second moment Gam = E[gA gB'] from two independent half batches (no noise bias), mean Hessian H by Stein's identity, noise level
usage: cov.py out batches [seed] [start file: mean edit by a previous stage]      edits in units of SC_, root xy in the heading frame of the window start"""
import os,sys,time; sys.path[:0]=['/data/private/user8/opensource/icml_exec_rate/pilot10','/data/private/user8/opensource/icml_exec_rate/pilot19','/data/private/user8/opensource/icml_exec_rate/pilot20']; from p10 import *; from pool import pool
def rotxy(z,h,inv=False):
    """[n,...,k,35] world -> heading frame of h [n,2]"""
    s=-1. if inv else 1.; hx,hy=[h[:,i].view(-1,*[1]*(z.dim()-2)) for i in (0,1)]; o=z.clone(); o[...,0]=hx*z[...,0]+s*hy*z[...,1]; o[...,1]=-s*hy*z[...,0]+hx*z[...,1]; return o
def head(q): R=q2m(q[...,3:7]); h=R[...,:2,0]; return h/h.norm(dim=-1,keepdim=True)
class Win:
    """all windows of m motions, N candidates each; keeps the start states between calls"""
    def __init__(s,o,Q,N,H=40,E_=20):
        s.o,s.Q,s.N,s.H,s.E=o,Q,N,H,E_; m,T,_=Q.shape; s.m,s.T=m,T; st=torch.arange(0,T-1,E_,device=D); W=s.W=len(st); assert o.n==m*W*N; s.G=T//KN+1+(H+LA)//KN+2; s.k=H//KN+1; s.ke=E_//KN; s.mid=torch.arange(m,device=D).repeat_interleave(W*N); w=torch.arange(m*W,device=D); s.t0=st.repeat(m); s.mw=torch.arange(m,device=D).repeat_interleave(W); s.kn=(s.t0//KN)[:,None]+torch.arange(s.k,device=D); s.T0=s.t0.repeat_interleave(N); s.S=None; s.first=(s.T0==0); s.left=torch.where(s.t0==0,w+W-1,w-1).repeat_interleave(N)*N; s.h=head(Q[s.mw,s.t0]); s.free=torch.ones(m*W,s.k,1,device=D); s.free[s.t0>0,0]=0.
    def run(s,U,dz):
        """U [m,G,35] knots, dz [m*W,N,k,35] offsets in the knots' own form (world frame). returns per-step cost [m*W,N,H]; advances the start states"""
        V=U[s.mw[:,None],s.kn][:,None]+dz; F_=V.flatten(0,1); cmd,ref=s.o.window(s.Q,s.mid,s.T0,s.H+LA,torch.cat((F_,F_[:,-1:]),1)); S=s.S
        if S is not None: S['qp']=S['qp'].clone(); S['qp'][s.left,:2]=ref[:,0,:2]
        c,K,_=s.o.run(cmd,ref,s.H,S,s.left if S is not None else None,None if S is None else s.first,keep=s.E); s.last=S; s.S=K; return c.view(s.m*s.W,s.N,s.H)
    def settle(s,U,n): z=torch.zeros(s.m*s.W,s.N,s.k,35,device=D); [s.run(U,z) for _ in range(n)]
    def own(s,U,new):
        """write the owned knots of every window; new [m*W,k,35]"""
        U=U.clone(); o=s.kn[:,1:s.ke+1]; U[s.mw[:,None],o]=new[:,1:s.ke+1]; z=s.t0==0; U[s.mw[z],0]=new[z,0]; return U
def score_cost(c): w=torch.ones(c.shape[-1],device=D); w[-1]=5.; return (c*w).mean(-1)
if __name__=='__main__':
    out,nb=sys.argv[1],int(sys.argv[2]); sd=int(sys.argv[3]) if len(sys.argv)>3 else 0; O,_,zz=pool(); n=zz['n']; s0=np.cumsum(n)-n; q=zz['q']; O=O[::-1]; B=10; N=40; o=TTC(B*20*N); o.g.manual_seed(sd); d=175; Ga=torch.zeros(d,d,device=D,dtype=torch.double); He=Ga.clone(); mg=torch.zeros(d,device=D,dtype=torch.double); st=[]; t0=time.time(); nw=0
    for b in range(nb):
        id=O[(sd*nb+b)*B:(sd*nb+b+1)*B]; Q=torch.tensor(np.stack([q[s0[i]+j*400:s0[i]+(j+1)*400] for i,j in id]).astype('f')).to(D); w=Win(o,Q,N); U=torch.zeros(B,w.G,35,device=D); w.settle(U,3)
        for r in range(3):
            z=torch.randn(w.m*w.W,N,w.k,35,device=D,generator=o.g)*w.free[:,None]; keep=w.S; c=w.run(U,rotxy(z,w.h,True)*SC_); w.S=keep; y=score_cost(c); ok=(w.t0>0)&(y.max(1).values<.3); y=y[ok]; x=z[ok].flatten(2); f=lambda a,b:((a-a.mean(1,keepdim=True))[:,:,None]*b).sum(1)/(a.shape[1]-1); gA,gB=f(y[:,:20],x[:,:20]).double(),f(y[:,20:],x[:,20:]).double(); Ga+=(gA.T@gB+gB.T@gA)/2; mg+=(gA+gB).sum(0)/2; yc=(y-y.mean(1,keepdim=True)).double(); xf=x.double(); He+=torch.einsum('wn,wna,wnb->ab',yc,xf,xf)/(N-1)
            nw+=len(y); st.append([float(y.mean()),float(y.var(1).mean()),float((gA*gB).sum(1).mean())])
        if b%10==9: a=np.array(st).mean(0); print(f'batch {b+1} windows {nw} mean cost {a[0]*1e4:.1f} cm^2, variance over candidates {a[1]*1e8:.1f}, linear part {a[2]*1e8:.1f} cm^4  s {time.time()-t0:.0f}',flush=True)
    Ga/=nw; He/=nw; mg/=nw; a=np.array(st).mean(0); torch.save(dict(Ga=Ga.cpu(),He=He.cpu(),mg=mg.cpu(),stat=a,nw=nw),out); k=slice(35,175); l=torch.linalg.eigvalsh(Ga[k,k]).flip(0)*1e8; h=torch.linalg.eigvalsh(He[k,k]).flip(0)*1e4
    print('gradient eigenvalues (cm^4)',' '.join(f'{x:.2f}' for x in l[:20].tolist()),'... sum',float(l.sum()),'cumulative share at 5,10,20,40',[round(float(l[:i].sum()/l.sum()),2) for i in (5,10,20,40)]); print('Hessian eigenvalues (cm^2)',' '.join(f'{x:.2f}' for x in h[:20].tolist()),'... min',float(h.min()),'sum',float(h.sum())); print('JOB_OK')
