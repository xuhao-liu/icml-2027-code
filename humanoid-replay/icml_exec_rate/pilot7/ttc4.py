"""command optimization through closed-loop simulation: receding horizon against all windows at once (PROTOCOL.md)"""
import sys,time,json,numpy as np,torch
sys.path.insert(0,'/data/private/user8/opensource/icml_exec_rate/pilot1'); from lib import *
D='cuda:0'; KN=10; LA=6; SC_=torch.tensor([.055,.055,.0275]+[.0825]*3+[.1375]*29,device=D)
def expq(w): a=w.norm(dim=-1,keepdim=True).clamp(min=1e-9); return torch.cat((torch.cos(a/2),torch.sin(a/2)*w/a),-1)
def qmul(a,b): return torch.stack((a[...,0]*b[...,0]-(a[...,1:]*b[...,1:]).sum(-1),*(a[...,:1]*b[...,1:]+b[...,:1]*a[...,1:]+torch.cross(a[...,1:],b[...,1:],dim=-1)).unbind(-1)),-1)
def real(num,T):
    O=[]
    for f in ('val.npz','ht640.npz'):
        z=np.load(L+f); m=z['n']; s=np.cumsum(m)-m; q=z['q']
        for i in np.flatnonzero(m>=T+5):
            x=q[s[i]:s[i]+T]; w,X,y,Z=x[:,3:7].T
            if np.abs(2*(w*y-X*Z)).max()<np.sin(np.pi/3): O.append(x)
    np.random.default_rng(1).shuffle(O); return torch.tensor(np.stack(O[:num]).astype('f')).to(D)
class TTC:
    def __init__(s,n): s.n=n; s.e=E.Env(n,D,motions='val.npz',lim=2); s.e.train=False; s.fk=s.e.fk; s.g=torch.Generator(device=D).manual_seed(0); s.steps=0
    def pts(s,q): p,_=s.fk(q[:,7:],None,q2m(q[:,3:7])); return p+q[:,None,:3]
    def window(s,Q,mid,t0,Lw,U):
        """reference frames t0..t0+Lw-1 of motion mid with knot offsets U [n,k,35] whose first knot sits at frame t0 (a multiple of KN)"""
        T=Q.shape[1]; ix=(t0[:,None]+torch.arange(Lw,device=D)).clamp(max=T-1); r=Q[mid[:,None],ix]; f=torch.arange(Lw,device=D)/KN; a=f.long().clamp(max=U.shape[1]-1); b=(a+1).clamp(max=U.shape[1]-1); w=(f-f.floor())[None,:,None]; o=U[:,a]*(1-w)+U[:,b]*w; return torch.cat((r[...,:3]+o[...,:3],qmul(r[...,3:7],expq(o[...,3:6])),r[...,7:]+o[...,6:]),-1),r
    def state(s): e=s.e; return dict(qp=e.qp.clone(),qv=e.qv.clone(),wsa=e.wsa.clone(),last=e.last.clone(),C={k:v.clone() for k,v in e.C.items()})
    def put(s,S,i):
        e=s.e; e.qp[:]=S['qp'][i]; e.qv[:]=S['qv'][i]; e.wsa[:]=S['wsa'][i]; e.last=S['last'][i].clone()
        for k in e.C: e.C[k][:]=S['C'][k][i]
    @torch.no_grad()
    def run(s,cmd,ref,H,S=None,i=None,fresh=None,keep=0,noise=0.):
        """cmd, ref [n,Lw,36]; start from S[i] or from the reference (fresh = mask of worlds that start at the reference). returns per-step cost [n,H] and the state after `keep` steps"""
        e=s.e; n=s.n; ids=torch.arange(n,device=D); e.M=Mot(cmd,s.fk,D); e.reset(ids,torch.zeros(n,dtype=torch.long,device=D),ids); dq=torch.cat(((ref[:,1,:3]-ref[:,0,:3])*50,torch.zeros(n,3,device=D),(ref[:,1,7:]-ref[:,0,7:])*50),1); q0,v0=ref[:,0].clone(),dq
        if S is not None: s.put(S,i); 
        f=torch.ones(n,dtype=torch.bool,device=D) if fresh is None else fresh; e.qp[f]=q0[f]; e.qv[f]=v0[f]; e.wsa[f]=0.; e.last[f]=0.
        if fresh is not None and f.any(): x=torch.nonzero(f)[:,0]; e.net.reset(e.C,x)
        if noise: e.qp[:,7:]+=noise*torch.randn(n,29,device=D,generator=s.g)
        P=s.pts(ref[:,1:H+1].reshape(-1,36)).view(n,H,14,3); c=torch.empty(n,H,device=D); K=None; X=torch.empty(n,H,36,device=D)
        for t in range(H):
            e.sense(); a=e.net(e.base(),e.C); e.physics(a); e.t+=1; q=torch.nan_to_num(e.qp,nan=9.,posinf=9.,neginf=-9.); c[:,t]=(s.pts(q)-P[:,t]).square().sum(-1).mean(1).clamp(max=1.); X[:,t]=q
            if t+1==keep: K=s.state()
        s.steps+=H; return c,K,X
def J(c,U,E_): w=torch.ones_like(c); w[:,-1]=5.; return (c*w).mean(1)+2e-5*(U/SC_).square().mean((1,2))
def cem(cost,V,ne=9):
    """cost [w,N], V [w,N,k,35] -> elite mean and std"""
    i=cost.topk(ne,1,largest=False).indices; v=torch.gather(V,1,i[:,:,None,None].expand(-1,-1,*V.shape[2:])); return v.mean(1),v.std(1,unbiased=False)
def seq(o,Q,I,N,H,E_,mean=False):
    m,T,_=Q.shape; assert o.n==m*N; G=T//KN+1+(H+LA)//KN+1; U=torch.zeros(m,G,35,device=D); mid=torch.arange(m,device=D).repeat_interleave(N); k=H//KN+1; S=None; idx=None; zero=torch.zeros(m*N,dtype=torch.long,device=D)
    for t0 in range(0,T-1,E_):
        b=t0//KN; mu=U[:,b:b+k].clone(); sd=SC_.expand(m,k,35).clone(); best=torch.full((m,),9e9,device=D); Bu=mu.clone(); BS=None
        for it in range(I):
            V=mu[:,None]+sd[:,None]*torch.randn(m,N,k,35,device=D,generator=o.g); V[:,0]=mu
            if t0==0: pass
            F_=V.flatten(0,1); cmd,ref=o.window(Q,mid,zero+t0,H+LA,torch.cat((F_,F_[:,-1:]),1)); c,K,_=o.run(cmd,ref,H,S,idx,None if S is None else torch.zeros(m*N,dtype=torch.bool,device=D),keep=E_); j=J(c,F_,E_).view(m,N); v,i=j.min(1); w=torch.arange(m,device=D)*N+i; g=v<best; best=torch.where(g,v,best); Bu=torch.where(g[:,None,None],V[torch.arange(m,device=D),i],Bu)
            new=dict(qp=K['qp'][w],qv=K['qv'][w],wsa=K['wsa'][w],last=K['last'][w],C={a:x[w] for a,x in K['C'].items()}); BS=new if BS is None else {a:(torch.where(g.view(-1,*[1]*(new[a].dim()-1)),new[a],BS[a]) if a!='C' else {z:torch.where(g.view(-1,*[1]*(new['C'][z].dim()-1)),new['C'][z],BS['C'][z]) for z in new['C']}) for a in new}; mu,sd=cem(j,V); sd=torch.maximum(sd,.1*SC_)
        if mean:
            F_=mu[:,None].expand(-1,N,-1,-1).flatten(0,1); cmd,ref=o.window(Q,mid,zero+t0,H+LA,torch.cat((F_,F_[:,-1:]),1)); _,K,_=o.run(cmd,ref,E_,S,idx,None if S is None else torch.zeros(m*N,dtype=torch.bool,device=D),keep=E_); w=torch.arange(m,device=D)*N; Bu=mu; BS=dict(qp=K['qp'][w],qv=K['qv'][w],wsa=K['wsa'][w],last=K['last'][w],C={a:x[w] for a,x in K['C'].items()})
        U[:,b:b+k]=Bu; S=BS; idx=mid
    return U
def par(o,Q,p,N,H,E_,trace=None,xy0=True,joint=False):
    m,T,_=Q.shape; st=torch.arange(0,T-1,E_,device=D); W=len(st); assert o.n==m*W*N; G=T//KN+1+(H+LA)//KN+2; k=H//KN+1; ke=E_//KN; U=torch.zeros(m,G,35,device=D); sd=SC_.expand(m,G,35).clone(); mid=torch.arange(m,device=D).repeat_interleave(W*N); w=torch.arange(m*W,device=D); t0=st.repeat(m); mw=torch.arange(m,device=D).repeat_interleave(W); kn=(t0//KN)[:,None]+torch.arange(k,device=D); T0=t0.repeat_interleave(N); S=None; first=(T0==0); left=torch.where(t0==0,w+W-1,w-1).repeat_interleave(N)*N
    for it in range(p):
        mu=U[mw[:,None],kn]; s_=sd[mw[:,None],kn]; s_=s_.clone(); s_[t0>0,0]=0.; V=mu[:,None]+s_[:,None]*torch.randn(m*W,N,k,35,device=D,generator=o.g); V[:,0]=mu; F_=V.flatten(0,1); cmd,ref=o.window(Q,mid,T0,H+LA,torch.cat((F_,F_[:,-1:]),1)); 
        if S is not None and xy0: S['qp']=S['qp'].clone(); S['qp'][left,:2]=ref[:,0,:2]
        c,S,_=o.run(cmd,ref,H,S,left if S is not None else None,None if S is None else first,keep=E_); j=J(c,F_,E_).view(m*W,N); j=j.view(m,W,N).sum(1,keepdim=True).expand(-1,W,-1).reshape(m*W,N) if joint else j; a,b=cem(j,V); own=kn[:,1:ke+1]; U[mw[:,None],own]=a[:,1:ke+1]; sd[mw[:,None],own]=torch.maximum(b[:,1:ke+1],.1*SC_); z=t0==0; U[mw[z],0]=a[z,0]; sd[mw[z],0]=torch.maximum(b[z,0],.1*SC_)
        if trace is not None: trace.append(U.clone())
    return U
def replay(o,Q,U,R=4):
    m,T,_=Q.shape; pad=o.n-m*R; mid=torch.arange(m,device=D).repeat_interleave(R); mid=torch.cat((mid,mid[:1].expand(pad))); cmd,ref=o.window(Q,mid,torch.zeros_like(mid),T+LA,U[mid]); H=T-1; e=o.e
    c,_,X=o.run(cmd,ref,H,noise=1e-3); k=m*R; err=torch.stack([(o.pts(X[:k,t])-o.pts(ref[:k,t+1])).norm(dim=-1).mean(1) for t in range(0,H,2)],1); d=((X[:k,:,2]-ref[:k,1:H+1,2]).abs()>.25)|((q2m(X[:k,:,3:7])[...,2,:]*q2m(ref[:k,1:H+1,3:7])[...,2,:]).sum(-1)<np.cos(1.)); return 100*err.mean(1).view(m,R).mean(1),d.any(1).view(m,R).float().mean(1)
def trim(o,Q,U,K,H,E_,S=None,trace=None,warm=0,noise=0.,gain=1.):
    """K cheap passes with the mean command only (one world per window): carry states, and cancel the measured drift of every window with a prefix sum of ramps.
    The tracker sees only displacements of the reference, so a constant horizontal offset of all later knots changes nothing for later windows."""
    m,T,_=Q.shape; st=torch.arange(0,T-1,E_,device=D); W=len(st); n=o.n; R=n//(m*W); assert R>=1; mid=torch.arange(m,device=D).repeat_interleave(W*R); mid=torch.cat((mid,mid[:1].expand(n-len(mid)))); t0=st.repeat_interleave(R).repeat(m); t0=torch.cat((t0,t0[:1].expand(n-len(t0)))); k=H//KN+1; first=t0==0; w=torch.arange(m*W*R,device=D)//R; left=((w-1).clamp(min=0)*R+torch.arange(m*W*R,device=D)%R); left=torch.cat((left,left[:1].expand(n-len(left)))); ke=E_//KN; U=U.clone(); G=U.shape[1]
    for it in range(K):
        kn=(t0//KN)[:,None]+torch.arange(k,device=D); F_=U[mid[:,None],kn.clamp(max=G-1)]; cmd,ref=o.window(Q,mid,t0,H+LA,torch.cat((F_,F_[:,-1:]),1))
        if S is not None: S['qp']=S['qp'].clone(); S['qp'][left,:2]=ref[:,0,:2]
        c,S,X=o.run(cmd,ref,E_,S,left if S is not None else None,None if S is None else first,keep=E_,noise=noise); r=(X[:,E_-1,:2]-ref[:,E_,:2])[:m*W*R].view(m,W,R,2).mean(2) # drift of each window
        f=torch.arange(G,device=D)/ke; j=f.long(); a=(f-j)[None,:,None]; cs=(0. if it<warm else gain)*torch.cat((torch.zeros(m,1,2,device=D),r.cumsum(1)),1); g=lambda i:cs[:,i.clamp(max=W)]; U[...,:2]-=g(j)*(1-a)+g(j+1)*a
        if trace is not None: trace.append(U.clone())
    return U
def indep(o,Q,I,N,H,E_,B=20):
    """windows optimized independently: each starts B frames early from the reference pose; no exchange between windows"""
    m,T,_=Q.shape; st=torch.arange(0,T-1,E_,device=D); W=len(st); G=T//KN+1+(H+LA)//KN+2; ke=E_//KN; b=B//KN; k=(B+H)//KN+1; U=torch.zeros(m,G,35,device=D); mid=torch.arange(m,device=D).repeat_interleave(W*N); t0=(st-B).clamp(min=0).repeat(m); off=((st.repeat(m)-t0)//KN); T0=t0.repeat_interleave(N); mw=torch.arange(m,device=D).repeat_interleave(W); mu=torch.zeros(m*W,k,35,device=D); sd=SC_.expand(m*W,k,35).clone()
    for it in range(I):
        V=mu[:,None]+sd[:,None]*torch.randn(m*W,N,k,35,device=D,generator=o.g); V[:,0]=mu; F_=V.flatten(0,1); cmd,ref=o.window(Q,mid,T0,B+H+LA,torch.cat((F_,F_[:,-1:]),1)); c,_,_=o.run(cmd,ref,B+H); mu,sd=cem(J(c,F_,E_).view(m*W,N),V); sd=torch.maximum(sd,.1*SC_)
    # stitch: every window gives the knots after its first frame up to its end; horizontal offsets are accumulated so that they stay continuous
    own=(st.repeat(m)//KN)[:,None]+1+torch.arange(ke,device=D); loc=off[:,None]+torch.arange(ke+1,device=D); x=mu[torch.arange(m*W,device=D)[:,None],loc]; d=(x[:,-1,:2]-x[:,0,:2]).view(m,W,2); base=torch.cat((torch.zeros(m,1,2,device=D),d.cumsum(1)[:,:-1]),1).flatten(0,1); U[mw[:,None],own]=x[:,1:]; U[mw[:,None],own,:2]=x[:,1:,:2]-x[:,:1,:2]+base[:,None]; z=(t0==0)&(st.repeat(m)==0); U[mw[z],0,2:]=x[z,0,2:]; return U
