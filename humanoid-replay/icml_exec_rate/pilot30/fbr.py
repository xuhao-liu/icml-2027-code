from rj import *
def yaw(q): return torch.atan2(2*(q[...,0]*q[...,3]+q[...,1]*q[...,2]),1-2*(q[...,2]**2+q[...,3]**2))
def replay(o,Q,U,g,R=8,noise=1e-3,seed=4321,loc=0.,gy=0.,lag=0,parts=False):
    """-> global error, local error, fall share per clip (cm, cm, fraction); same metric as p10.score"""
    m,T,_=Q.shape; mid=torch.arange(m,device=D).repeat_interleave(R); o.g.manual_seed(seed); G=T//KN+6; U=torch.nn.functional.pad(U[:,:G],(0,0,0,max(0,G-U.shape[1])))[mid].clone(); n=m*R; off=torch.zeros(n,G+4,2,device=D); z=torch.zeros(n,dtype=torch.long,device=D); ids=torch.arange(n,device=D); S=None; offy=torch.zeros(n,G+4,device=D); XY=[]; gl=lo=0.; c=0; bad=torch.zeros(n,dtype=torch.bool,device=D)
    for t0 in range(0,T-1,KN):
        b=t0//KN; cmd,ref=o.window(Q,mid,z+t0,KN+LA,U[:,b:b+3]); _,S,X=o.run(cmd,ref,KN,S,None if S is None else ids,None if S is None else z.bool(),keep=KN,noise=noise if S is None else 0.)
        for t in range(0,KN,2):
            if t0+t>=T-1: break
            p,r=o.pts(X[:,t]),o.pts(ref[:,t+1]); gl=gl+(p-r).norm(dim=-1).mean(1); p[...,:2]-=X[:,t,None,:2]; r[...,:2]-=ref[:,t+1,None,:2]; lo=lo+(p-r).norm(dim=-1).mean(1); c+=1
        bad|=(((X[:,:,2]-ref[:,1:KN+1,2]).abs()>.25)|((q2m(X[:,:,3:7])[...,2,:]*q2m(ref[:,1:KN+1,3:7])[...,2,:]).sum(-1)<np.cos(1.))).any(1)
        if parts: XY.append((X[:,::5,:2]-ref[:,1:KN+1:5,:2]).cpu())
        if gy: dy=yaw(X[:,-1,3:7])-yaw(ref[:,KN,3:7]); dy=torch.atan2(dy.sin(),dy.cos()); sy=(-gy*(dy+offy[:,b+2]-offy[:,b+1])).clamp(-.15,.15); U[:,b+3:,5]+=sy[:,None]; offy[:,b+3:]+=sy[:,None]
        if g: d=X[:,-1,:2]-ref[:,KN,:2]+loc*torch.randn(n,2,device=D,generator=o.g); b+=1; s=(-g*(d+off[:,b+1]-off[:,b])).clamp(-.15,.15); U[:,b+2:,:2]+=s[:,None]; off[:,b+2:]+=s[:,None]
    f=lambda x:x.view(m,R).mean(1).cpu().numpy()
    if parts: x=torch.cat(XY,1).view(m,R,-1,2); mu=x.mean(1); v=(x-mu[:,None]).square().sum(3).sum(1)/(R-1); return 100*f(gl/c),100*f(lo/c),f(bad.float()),1e4*(mu.square().sum(2)-v/R).mean(1).numpy(),1e4*v.mean(1).numpy()
    return 100*f(gl/c),100*f(lo/c),f(bad.float())
