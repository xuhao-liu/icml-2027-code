"""the simplest rival of any command optimizer: move the commanded path against the measured position error while the robot runs. No simulation, no search.
usage: simple.py first m T gain,yaw,every,noise_cm[,file of knots to add] ..."""
import sys,time; sys.path.insert(0,'/data/private/user8/opensource/icml_exec_rate/pilot7'); from ttc4 import *
def yaw(q): w,x,y,z=q.unbind(-1); return torch.atan2(2*(w*z+x*y),1-2*(y*y+z*z))
def feed(o,Q,g,gy,ev,nz,R=8,U0=None):
    """every `ev` frames (a multiple of KN) the next knots move by -g x (measured xy error); U0 = optimized knots to start from. returns per-motion error, fall rate"""
    m,T,_=Q.shape; n=m*R; assert o.n==n; mid=torch.arange(m,device=D).repeat_interleave(R); o.g.manual_seed(99); k=(ev+LA)//KN+2; S=None; off=torch.zeros(n,35,device=D); er=0; c=0; fall=torch.zeros(n,dtype=torch.bool,device=D); ids=torch.arange(n,device=D); zero=torch.zeros(n,dtype=torch.long,device=D); no=torch.zeros(n,dtype=torch.bool,device=D); G=T//KN+k+2; base=torch.zeros(m,G,35,device=D)
    if U0 is not None: base[:,:min(G,U0.shape[1])]=U0[:,:G].to(D)
    d=torch.zeros(n,35,device=D)
    for t0 in range(0,T-1,ev):
        new=off-d; F_=base[mid,t0//KN:t0//KN+k].clone(); F_[:,0]+=off; F_[:,1:]+=new[:,None]; cmd,ref=o.window(Q,mid,zero+t0,ev+LA,F_); _,S,X=o.run(cmd,ref,ev,S,None if S is None else ids,None if S is None else no,keep=ev,noise=1e-3 if t0==0 else 0.)
        # the offset really reached at the end of this stretch
        f=min(ev/KN,1.); off=off*(1-f)+new*f
        for t in range(0,ev,2):
            if t0+t+1<T: er=er+(o.pts(X[:,t])-o.pts(ref[:,t+1])).norm(dim=-1).mean(1); c+=1
        fall|=((X[:,:,2]-ref[:,1:ev+1,2]).abs()>.25).any(1); d=torch.zeros(n,35,device=D); d[:,:2]=g*(X[:,-1,:2]-ref[:,ev,:2]+.01*nz*torch.randn(n,2,device=D,generator=o.g)).clamp(-.3,.3); dy=yaw(X[:,-1,3:7])-yaw(ref[:,ev,3:7]); d[:,5]=gy*torch.atan2(dy.sin(),dy.cos()).clamp(-.3,.3)
    return (100*er/c).view(m,R).mean(1),fall.float().view(m,R).mean(1)
if __name__=='__main__':
    first,m,T=map(int,sys.argv[1:4]); Q=real(first+m,T)[first:]; m=len(Q); o=TTC(m*8); t0=time.time(); print('clips',m)
    for a in sys.argv[4:]:
        p=a.split(','); g,gy,ev,nz=float(p[0]),float(p[1]),int(p[2]),float(p[3]); e,f=feed(o,Q,g,gy,ev,nz,U0=torch.load(p[4]) if len(p)>4 else None); print(f'feedback gain {g} yaw {gy} every {ev} noise {nz} cm {p[4] if len(p)>4 else ""}: error {float(e.mean()):6.2f} cm median {float(e.median()):.2f} max {float(e.max()):.2f} falls {100*float(f.mean()):.1f}%  s {time.time()-t0:.0f}',flush=True)
    print('JOB_OK')