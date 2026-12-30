"""data for a context-dependent joint response: whole 8 s runs with all knots perturbed; per window the error change against knots b-2..b+5. usage: jd.py shard shards batches"""
import os,sys; sys.path[:0]=['/data/private/user8/opensource/icml_exec_rate/pilot20','/data/private/user8/opensource/icml_exec_rate/pilot11']
from jt import *; from gd import FR
from hg import HTTC as TTC,ema
KP,KN_=2,8
def feat8(Z,b): G=Z.shape[-2]; i=torch.arange(b-KP,b-KP+KN_,device=D); v=((i>=0)&(i<G)).float()[:,None]; return Z[...,i.clamp(0,G-1),:]*v
def ctx(o,Q,U,mw,t0,q,v):
    """Q [m,T,36], U [m,G,35], window list (mw,t0), actual state q,v at t0 (world). heading frame of the reference at t0, origin at the commanded xy"""
    n=len(mw); T=Q.shape[1]; k=7; kn=(t0//KN)[:,None]+torch.arange(k,device=D); F_=U[mw[:,None],kn.clamp(max=U.shape[1]-1)]; cmd,_=o.window(Q,mw,t0,50,F_); p0=(t0-10).clamp(min=0); Fp=U[mw[:,None],(p0//KN)[:,None]+torch.arange(3,device=D)]; pc,_=o.window(Q,mw,p0,6,Fp); past=pc[:,[0,5]]; fut=cmd[:,FR[FR>=0]]; r=torch.cat((past,fut),1); L_=r.shape[1]; h=head(Q[mw,t0]); org=cmd[:,0,:2]
    def loc(v): hx,hy=h[:,0].view(-1,*[1]*(v.dim()-2)),h[:,1].view(-1,*[1]*(v.dim()-2)); return torch.stack((hx*v[...,0]+hy*v[...,1],-hy*v[...,0]+hx*v[...,1],v[...,2]),-1)
    o3=torch.cat((org,torch.zeros(n,1,device=D)),1); pt=lambda x:torch.cat([s_pts(o,y) for y in x.split(4096)]); c=loc(pt(r.reshape(-1,36)).view(n,L_,14,3)-o3[:,None,None]); R=q2m(r[...,3:7]); q=q.clone(); dxy=q[:,:2]-org; q[:,:2]=org; Ra=q2m(q[:,3:7]); f=[c.flatten(1),r[...,7:].flatten(1),loc(R[...,:,0]).flatten(1),loc(R[...,:,2]).flatten(1),loc(pt(q)-o3[:,None]).flatten(1),q[:,7:]-cmd[:,0,7:],loc(Ra[...,:,0]),loc(Ra[...,:,2]),loc(v[:,:3]),v[:,3:6],v[:,6:]*.1]; return torch.cat(f,1)
def s_pts(o,q): return o.pts(q)
SI=torch.tensor(SUB,device=D)
def errs(o,X,ref,cmd,h,t):
    """X, ref, cmd [n,T,36] (X[:,t] is the state after step t, i.e. at frame t+1), h [n,2] -> weighted error [n,420] of the window at t with xy reset at its start"""
    n=len(X); a=X[:,t+SI].reshape(-1,36); r=ref[:,t+SI+1].reshape(-1,36); e=(o.pts(a)-o.pts(r)).view(n,10,14,3)
    if t: dx=(X[:,t-1,:2]-cmd[:,t,:2])[:,None,None]; e=torch.cat((e[...,:2]-dx,e[...,2:]),-1)
    hx,hy=h[:,0].view(-1,1,1),h[:,1].view(-1,1,1); return torch.stack((hx*e[...,0]+hy*e[...,1],-hy*e[...,0]+hx*e[...,1],e[...,2]),-1).clamp(-1,1).reshape(n,420)*WV.sqrt()
if __name__=='__main__':
    k,K,nb=map(int,sys.argv[1:4]); O,_,zz=pool(); nn_=zz['n']; s0=np.cumsum(nn_)-nn_; q=zz['q']; O=O[::-1]; B=20; N=40; T=400; o=TTC(B*N); o1=TTC(B*20); o.g.manual_seed(2000+k); t0_=time.time(); buf=[]; tot=0; G=T//KN+6; mid=torch.arange(B,device=D).repeat_interleave(N)
    for b in range(k,nb*K,K):
        id=O[b*B:(b+1)*B]
        if len(id)<B: break
        Q=ema(torch.tensor(np.stack([q[s0[i]+j*400:s0[i]+(j+1)*400] for i,j in id]).astype('f')).to(D)); U=torch.zeros(B,G,35,device=D)
        for r in range(2):
            if r: U=.6*torch.rand(B,1,1,device=D,generator=o.g)*torch.randn(B,G,35,device=D,generator=o.g)*SC_
            sp=torch.exp(torch.rand(B,device=D,generator=o.g)*np.log(1/.3)+np.log(.3)); Z=sp[:,None,None,None]*torch.randn(B,N,G,35,device=D,generator=o.g); Z[:,0]=0.; V=U[:,None]+Z*SC_; cmd,ref=o.window(Q,mid,torch.zeros_like(mid),T+LA,V.flatten(0,1)); QV=[]
            _,_,X,XV=runv(o,cmd,ref,T-1); fall=((X[:,:,2]-ref[:,1:T,2]).abs()>.25).view(B,N,-1); E0=[]
            for t in range(0,T-41,20):
                h=head(Q[:,t]); e=errs(o,X,ref,cmd,h.repeat_interleave(N,0),t).view(B,N,420); E0.append(e[:,0]); ok=~fall[:,:,:t+40].any(2).any(1)&(e.square().sum(2).max(1).values<.3)
                if t==0 or not ok.any(): continue
                qs,vs=X.view(B,N,-1,36)[:,0,t-1],XV.view(B,N,-1,35)[:,0,t-1]; c=ctx(o,Q,U,torch.arange(B,device=D),torch.full((B,),t,device=D),qs,vs); z=rotxy(feat8(Z,t//KN),h).flatten(2); buf.append((c[ok].cpu(),z[ok].half().cpu(),(e[ok]*30).half().cpu(),torch.full((int(ok.sum()),),b*100+r))); tot+=int(ok.sum())
        if len(buf)>=500: torch.save([torch.cat([x[i] for x in buf]) for i in range(4)],f'jdh/{k}_{b:05d}.pt'); buf=[]; print(b,tot,f's {time.time()-t0_:.0f}',flush=True)
    print('JOB_OK')
