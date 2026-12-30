"""model-free iterative learning control on the whole motion: replay the command with the run-time feedback on, move every knot against the tracking error measured delay frames later, repeat; per clip the best iterate is kept.
cost: iterations x copies x 20 robot-steps per window. gains: joints+tilt+height (al), horizontal position and yaw (ag)"""
from rj import *; from fbr import yaw
def qc(q): return torch.cat((q[...,:1],-q[...,1:]),-1)
def qm(a,b): w,x,y,z=a.unbind(-1); W_,X_,Y_,Z_=b.unbind(-1); return torch.stack((w*W_-x*X_-y*Y_-z*Z_,w*X_+x*W_+y*Z_-z*Y_,w*Y_-x*Z_+y*W_+z*X_,w*Z_+x*Y_-y*X_+z*W_),-1)
def ilc(o,Q,al,ag,dl,I,g,gy,R=1,seed=99,noise=1e-3,hw=5,dg=None,U0=None):
    """al, ag, dl: tensors [m] (one setting per row of Q)"""
    m,T,_=Q.shape; G=T//KN+6; U=torch.zeros(m,G,35,device=D) if U0 is None else torch.nn.functional.pad(U0[:,:G],(0,0,0,max(0,G-U0.shape[1]))).clone(); mid=torch.arange(m,device=D).repeat_interleave(R); n=m*R; assert o.n==n; o.g.manual_seed(seed); z=torch.zeros(n,dtype=torch.long,device=D); ids=torch.arange(n,device=D); best=torch.full((m,),9e9,device=D); BU=U.clone(); H=[]
    for it in range(I):
        V=U[mid].clone(); off=torch.zeros(n,G+4,2,device=D); offy=torch.zeros(n,G+4,device=D); S=None; XX=[]; gl=lo=0.; c=0; bad=torch.zeros(n,dtype=torch.bool,device=D)
        for t0 in range(0,T-1,KN):
            b=t0//KN; cmd,ref=o.window(Q,mid,z+t0,KN+LA,V[:,b:b+3]); _,S,X=o.run(cmd,ref,KN,S,None if S is None else ids,None if S is None else z.bool(),keep=KN,noise=noise if S is None else 0.)
            for t in range(0,KN,2):
                if t0+t>=T-1: break
                p,r=o.pts(X[:,t]),o.pts(ref[:,t+1]); gl=gl+(p-r).norm(dim=-1).mean(1); p[...,:2]-=X[:,t,None,:2]; r[...,:2]-=ref[:,t+1,None,:2]; lo=lo+(p-r).norm(dim=-1).mean(1); c+=1
            bad|=(((X[:,:,2]-ref[:,1:KN+1,2]).abs()>.25)|((q2m(X[:,:,3:7])[...,2,:]*q2m(ref[:,1:KN+1,3:7])[...,2,:]).sum(-1)<np.cos(1.))).any(1)
            rq=ref[:,1:KN+1,3:7]; dq=qm(qc(rq),X[:,:,3:7]); dq=dq*torch.sign(dq[...,:1]+1e-9); rv=2*dq[...,1:]; XX.append(torch.cat((X[:,:,:3]-ref[:,1:KN+1,:3],rv,X[:,:,7:]-ref[:,1:KN+1,7:]),2))
            if gy: dy=yaw(X[:,-1,3:7])-yaw(ref[:,KN,3:7]); dy=torch.atan2(dy.sin(),dy.cos()); sy=(-gy*(dy+offy[:,b+2]-offy[:,b+1])).clamp(-.15,.15); V[:,b+3:,5]+=sy[:,None]; offy[:,b+3:]+=sy[:,None]
            if g: d=X[:,-1,:2]-ref[:,KN,:2]; b+=1; s=(-g*(d+off[:,b+1]-off[:,b])).clamp(-.15,.15); V[:,b+2:,:2]+=s[:,None]; off[:,b+2:]+=s[:,None]
        sc=((gl+3*lo)/c*100+500*bad.float()).view(m,R).mean(1); w=sc<best; best=torch.where(w,sc,best); BU=torch.where(w[:,None,None],U,BU); H.append(((gl/c*100).view(m,R).mean(1).cpu(),(lo/c*100).view(m,R).mean(1).cpu()))
        E=torch.cat(XX,1).view(m,R,-1,35).mean(1); L_=E.shape[1]; E[...,:3]=E[...,:3].clamp(-.15,.15); E[...,3:]=E[...,3:].clamp(-.4,.4); cs=torch.cat((torch.zeros(m,1,35,device=D),E.cumsum(1)),1); kt=torch.arange(G,device=D)*KN; m_=torch.arange(m,device=D)[:,None]
        def at(dd): a=(kt[None]+dd[:,None]-hw).clamp(0,L_-1).long(); e_=torch.maximum((kt[None]+dd[:,None]+hw).clamp(1,L_).long(),a+1); return (cs[m_,e_]-cs[m_,a])/(e_-a)[...,None]
        Ek=at(dl)
        if dg is not None: Eg=at(dg); Ek[...,:2]=Eg[...,:2]; Ek[...,5]=Eg[...,5]
        ga=al[:,None,None].expand(-1,1,35).clone(); ga[...,:2]=ag[:,None,None]; ga[...,5]=ag[:,None]; U=U-ga*Ek; lim=SC_*4; U=torch.maximum(torch.minimum(U,lim+0*U),-lim+0*U) if False else U
    return BU,best,H

def refine(TTC,Q,U,SC,Rs,I,al,ag,dl,dg,g,gy):
    """scale check (len(SC) x Rs replays), then I replays of model-free learning started from the kept command; the best replay decides. cost 20 (len(SC) Rs + I) robot-steps per window"""
    from fbr import replay
    m=len(Q); o=TTC(m*Rs); C=[replay(o,Q,U*f,g,R=Rs,gy=gy,seed=77) for f in SC]; k=np.stack([c[0]+3*c[1]+500*c[2] for c in C],1).argmin(1); U=U*torch.tensor(np.array(SC)[k],device=D).float()[:,None,None]; del o
    if I: o=TTC(m); v=lambda x:torch.full((m,),float(x),device=D); U=ilc(o,Q,v(al),v(ag),v(dl),I,g,gy,dg=v(dg),U0=U)[0]; del o
    torch.cuda.empty_cache(); return U
