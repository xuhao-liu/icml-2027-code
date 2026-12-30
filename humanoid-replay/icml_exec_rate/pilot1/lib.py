import sys,numpy as np,torch
L='/home/user8/borderline_run_storage/rejoin_learn_20261222/'; sys.path.insert(0,L)
import env as E
from env import q2m
torch.cuda.set_per_process_memory_fraction(.6)
N=50; DT=.02; C=35
def mdct(dev):
    n=torch.arange(2*N,device=dev).float(); k=torch.arange(N,device=dev).float(); w=torch.sin(np.pi*(n+.5)/(2*N)); return (2/N)**.5*w[:,None]*torch.cos(np.pi/N*(n[:,None]+.5+N/2)*(k[None]+.5))
def fwd(x,B):
    """x [w,T,c] with T=(m)*N, zero-extended by one hop on both sides -> coef [w,m+1,N,c]"""
    w,T,c=x.shape; z=torch.zeros(w,N,c,device=x.device); y=torch.cat((z,x,z),1); f=y.unfold(1,2*N,N); return torch.einsum('wmcn,nk->wmkc',f,B)
def inv(a,B):
    w,m,_,c=a.shape; f=torch.einsum('wmkc,nk->wmnc',a,B); y=torch.zeros(w,(m+1)*N,c,device=a.device)
    for i in range(m): y[:,i*N:(i+2)*N]+=f[:,i]
    return y[:,N:-N]
def m2q(R):
    t=R[...,0,0]+R[...,1,1]+R[...,2,2]; q=torch.stack((1+t,1+R[...,0,0]-R[...,1,1]-R[...,2,2],1-R[...,0,0]+R[...,1,1]-R[...,2,2],1-R[...,0,0]-R[...,1,1]+R[...,2,2]),-1).clamp(min=0).sqrt()/2; i=q.argmax(-1)
    w=torch.stack((q[...,0]*4*q[...,0],R[...,2,1]-R[...,1,2],R[...,0,2]-R[...,2,0],R[...,1,0]-R[...,0,1]),-1); x=torch.stack((R[...,2,1]-R[...,1,2],q[...,1]*4*q[...,1],R[...,0,1]+R[...,1,0],R[...,0,2]+R[...,2,0]),-1); y=torch.stack((R[...,0,2]-R[...,2,0],R[...,0,1]+R[...,1,0],q[...,2]*4*q[...,2],R[...,1,2]+R[...,2,1]),-1); z=torch.stack((R[...,1,0]-R[...,0,1],R[...,0,2]+R[...,2,0],R[...,1,2]+R[...,2,1],q[...,3]*4*q[...,3]),-1)
    o=torch.where((i==0)[...,None],w,torch.where((i==1)[...,None],x,torch.where((i==2)[...,None],y,z))); return o/o.norm(dim=-1,keepdim=True)
def rpy(R): return torch.atan2(R[...,2,1],R[...,2,2]),torch.asin((-R[...,2,0]).clamp(-1,1)),torch.atan2(R[...,1,0],R[...,0,0])
def rot(r,p,y):
    c,s=torch.cos,torch.sin; o=torch.zeros_like(r); i=o+1; X=torch.stack((i,o,o,o,c(r),-s(r),o,s(r),c(r)),-1).view(*r.shape,3,3); Y=torch.stack((c(p),o,s(p),o,i,o,-s(p),o,c(p)),-1).view(*r.shape,3,3); Z=torch.stack((c(y),-s(y),o,s(y),c(y),o,o,o,i),-1).view(*r.shape,3,3); return Z@Y@X
def unwrap(a):
    d=a[:,1:]-a[:,:-1]; d=(d+np.pi)%(2*np.pi)-np.pi; return torch.cat((a[:,:1],a[:,:1]+d.cumsum(1)),1)
def q2c(q):
    """[w,T,36] -> channels [w,T,35]: 29 joints, x, y, z, yaw, pitch, roll; position and yaw relative to frame 0"""
    r,p,y=rpy(q2m(q[...,3:7])); y=unwrap(y); y0=y[:,:1]; d=q[...,:2]-q[:,:1,:2]; c,s=torch.cos(y0),torch.sin(y0); return torch.cat((q[...,7:],torch.stack((c*d[...,0]+s*d[...,1],-s*d[...,0]+c*d[...,1],q[...,2],y-y0,p,r),-1)),-1)
def c2q(c): return torch.cat((c[...,29:32],m2q(rot(c[...,34],c[...,33],c[...,32])),c[...,:29]),-1)
class Mot:
    """motion bank from an array [w,T,36]"""
    def __init__(s,q,fk,dev):
        w,T,_=q.shape; s.q=q=q.reshape(-1,36); s.n=torch.full((w,),T,device=dev).long(); s.s=s.n.cumsum(0)-s.n; P=[];R=[]
        for b in range(0,len(q),200000): a=q[b:b+200000]; p,r=fk(a[:,7:],None,q2m(a[:,3:7])); P.append(p); R.append(torch.cat((r[...,0],r[...,2]),-1))
        s.p=torch.cat(P); s.r=torch.cat(R); v=torch.zeros(len(q),6,device=dev); same=torch.ones(len(q),dtype=torch.bool,device=dev); same[s.s+s.n-1]=False; k=torch.nonzero(same)[:,0]; v[k,:3]=(q[k+1,:3]-q[k,:3])*50; A,B=q2m(q[k,3:7]),q2m(q[k+1,3:7]); W=A.transpose(1,2)@B; v[k,3:]=torch.stack((W[:,2,1]-W[:,1,2],W[:,0,2]-W[:,2,0],W[:,1,0]-W[:,0,1]),-1)*25; e=s.s+s.n-1; v[e]=v[(e-1).clamp(min=0)]; s.v=v; dq=torch.zeros(len(q),29,device=dev); dq[k]=(q[k+1,7:]-q[k,7:])*50; s.dq=dq
class Sim:
    def __init__(s,n,dev='cuda:0'): s.n=n; s.dev=dev; s.e=E.Env(n,dev,motions='val.npz',lim=2)
    @torch.no_grad()
    def run(s,q,init=None):
        """execute references [w,T,36]; init = state source (the original reference) so every arm starts equally. returns executed qpos [w,T,36]"""
        e=s.e; e.train=False; out=[]
        for b in range(0,len(q),s.n):
            x=q[b:b+s.n]; m=len(x); i0=(x if init is None else init[b:b+s.n])
            if m<s.n: x=torch.cat((x,x[:1].expand(s.n-m,-1,-1))); i0=torch.cat((i0,i0[:1].expand(s.n-m,-1,-1)))
            torch.cuda.empty_cache(); ids=torch.arange(s.n,device=s.dev); e.M=Mot(i0,e.fk,s.dev); e.reset(ids,torch.ones(s.n,dtype=torch.long,device=s.dev),ids); e.M=Mot(x,e.fk,s.dev); T=x.shape[1]; O=torch.empty(s.n,T,36,device=s.dev); O[:,0]=i0[:,0]; O[:,1]=e.qp
            for t in range(1,T-1):
                if t%50==0: torch.cuda.empty_cache()
                e.sense(); a=e.net(e.base(),e.C); e.physics(a); e.t+=1; O[:,t+1]=torch.nan_to_num(e.qp,nan=0.,posinf=0.,neginf=0.)
            out.append(O[:m].clone())
        return torch.cat(out)
def body(q,fk):
    """heading-aligned, root-xy-relative keypoints with height [w,T,14,3]"""
    w,T,_=q.shape; O=[]
    for a in q.reshape(-1,36).split(200000):
        R=q2m(a[:,3:7]); y=torch.atan2(R[:,1,0],R[:,0,0]); o=torch.zeros_like(y); p,_=fk(a[:,7:],None,rot(o,o,-y)@R); p=p.clone(); p[...,2]+=a[:,2:3]; O.append(p)
    return torch.cat(O).view(w,T,14,3)
def fell(ex,ref):
    R,Q=q2m(ex[...,3:7]),q2m(ref[...,3:7]); return (((ex[...,2]-ref[...,2]).abs()>.25)|((R[...,2,:]*Q[...,2,:]).sum(-1)<np.cos(1.))).any(1)
def windows(f,num,T,seed):
    """windows from distinct clips, excluding those with |pitch|>60 deg (angle chart)"""
    z=np.load(L+f); n=z['n']; s=np.cumsum(n)-n; ok=np.flatnonzero(n>=T+5); r=np.random.default_rng(seed); r.shuffle(ok); q=z['q']; O=[]
    for i in ok:
        a=r.integers(0,n[i]-T); x=q[s[i]+a:s[i]+a+T]; w,X,y,Z=x[:,3:7].T
        if np.abs(2*(w*y-X*Z)).max()<np.sin(np.pi/3): O.append(x)
        if len(O)==num: break
    return torch.tensor(np.stack(O).astype('f'))