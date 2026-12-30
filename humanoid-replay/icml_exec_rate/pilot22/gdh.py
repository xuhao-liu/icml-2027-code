"""data for a context-dependent response: windows of training motions, 40 draws each around three commands (none, one and two damped steps of the pooled response). usage: gd.py shard shards batches"""
import os,sys; sys.path[:0]=["/data/private/user8/opensource/icml_exec_rate/pilot20","/data/private/user8/opensource/icml_exec_rate/pilot11"]
from gn import *; from sh2 import sub
from hg import HTTC as TTC,ema
FR=torch.arange(-10,50,5,device=D) # frames of the reference seen by the network, relative to the window start
def context(o,w,U,S1):
    """reference command around the window start (heading frame of the window) + actual start state. [m*W,C]"""
    m,T,_=w.Q.shape; n=m*w.W; F_=U[w.mw[:,None],w.kn]; cmd,ref=o.window(w.Q,w.mw,w.t0,w.H+LA,torch.cat((F_,F_[:,-1:]),1)); past=w.Q[w.mw[:,None],(w.t0[:,None]+FR[FR<0]).clamp(min=0)]; fut=cmd[:,FR[FR>=0].clamp(max=cmd.shape[1]-1)]; r=torch.cat((past,fut),1); L_=r.shape[1]; h=w.h; org=cmd[:,0,:3]
    def loc(v): hx,hy=h[:,0].view(-1,*[1]*(v.dim()-2)),h[:,1].view(-1,*[1]*(v.dim()-2)); return torch.stack((hx*v[...,0]+hy*v[...,1],-hy*v[...,0]+hx*v[...,1],v[...,2]),-1)
    p=o.pts(r.reshape(-1,36)).view(n,L_,14,3); c=loc(p-torch.cat((org[:,:2],torch.zeros(n,1,device=D)),1)[:,None,None]); R=q2m(r[...,3:7]); f=[c.flatten(1),r[...,7:].flatten(1),loc(R[...,:,0]).flatten(1),loc(R[...,:,2]).flatten(1)]
    q,v=S1['qp'].clone(),S1['qv'].clone(); l=torch.where(w.t0==0,torch.arange(n,device=D),torch.arange(n,device=D)-1); q,v=q[l],v[l]; z=w.t0==0; q[z]=cmd[z,0]; v[z]=0.; q[:,:2]=org[:,:2]; pa=o.pts(q); Ra=q2m(q[:,3:7]); f+=[loc(pa-torch.cat((org[:,:2],torch.zeros(n,1,device=D)),1)[:,None]).flatten(1),(q[:,7:]-cmd[:,0,7:]),loc(Ra[...,:,0]),loc(Ra[...,:,2]),loc(v[:,:3]),loc(v[:,3:6]) if False else v[:,3:6],v[:,6:]*.1]; return torch.cat(f,1)
if __name__=='__main__':
    k,K,nb=map(int,sys.argv[1:4]); O,_,zz=pool(); n=zz['n']; s0=np.cumsum(n)-n; q=zz['q']; O=O[::-1]; B=10; N=40; o=TTC(B*20*N); o1=TTC(B*20); o.g.manual_seed(1000+k); t0=time.time(); buf=[]; tot=0
    for b in range(k,nb*K,K):
        id=O[b*B:(b+1)*B]
        if len(id)<B: break
        Q=ema(torch.tensor(np.stack([q[s0[i]+j*400:s0[i]+(j+1)*400] for i,j in id]).astype('f')).to(D)); w=Win(o,Q,N); w1=Win(o1,Q,1); U=torch.zeros(B,w.G,35,device=D); m=w.m*w.W; ar=torch.arange(m,device=D); z1=torch.zeros(m,1,w.k,35,device=D); w1.settle(U,5)
        for r in range(1):
            S1=w1.S; cx=context(o,w,U,S1); s_=torch.exp(torch.rand(m,device=D,generator=o.g)*np.log(1/.3)+np.log(.3)); z=s_[:,None,None,None]*torch.randn(m,N,w.k,35,device=D,generator=o.g)*w.free[:,None]; z[:,0]=0.; w.S=sub(S1,ar.repeat_interleave(N)); c,E=runx(w,U,rotxy(z,w.h,True)*SC_); y=score_cost(c); ok=(w.t0>0)&(y.max(1).values<.3); E=E*WV.sqrt(); buf.append((cx[ok].cpu(),(z.flatten(2)[...,35:])[ok].half().cpu(),(E[ok]*30).half().cpu(),torch.full((int(ok.sum()),),b*100+r))); tot+=int(ok.sum())
            if False:
                e0=E[:,0]; st=-torch.linalg.solve(A@A.T+1e-3*torch.eye(140,device=D),(e0@A.T).T).T; st=torch.cat((torch.zeros(m,35,device=D),st),1).view(m,1,w.k,35); U=w.own(U,U[w.mw[:,None],w.kn]+rotxy(st,w.h,True)[:,0]*SC_); w1.settle(U,4)
        if len(buf)>=15: torch.save([torch.cat([x[i] for x in buf]) for i in range(4)],f'rdh/{k}_{b:05d}.pt'); buf=[]; print(b,tot,f's {time.time()-t0:.0f}',flush=True)
    print('JOB_OK')
