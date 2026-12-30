"""offline draws whose spread differs at random between body parts (root, legs, upper body) and knots; no correlation between knots. usage: gsd.py shard shards batches minutes      env TRK=h
same motions per batch number as rd/, so the held-out rule (batch % 20 == 7) is the same"""
import os,sys; P_='/data/private/user8/opensource/icml_exec_rate/'; sys.path[:0]=[P_+'pilot20',P_+'pilot11']; os.chdir(P_+'pilot22'); HG=os.environ.get('TRK')=='h'
from gd import *
if HG: from hg import HTTC as TTC,ema
k,K,nb=map(int,sys.argv[1:4]); lim=60*float(sys.argv[4]); O,_,zz=pool(); n=zz['n']; s0=np.cumsum(n)-n; q=zz['q']; O=O[::-1]; B=10; N=40; o=TTC(B*20*N); o1=TTC(B*20); o.g.manual_seed(5000+k); t0=time.time(); buf=[]; tot=0; part=torch.zeros(35,dtype=torch.long,device=D); part[6:18]=1; part[18:]=2; out='sdh' if HG else 'sd'
def mask(m,c): # multipliers of c groups: lognormal, a quarter switched off, never all
    a=torch.exp(.5*torch.randn(m,c,device=D,generator=o.g)); on=torch.rand(m,c,device=D,generator=o.g)<.75; on[torch.arange(m,device=D),torch.randint(c,(m,),device=D,generator=o.g)]=True; return a*on
for b in range(k,nb*K,K):
    id=O[b*B:(b+1)*B]
    if len(id)<B or time.time()-t0>lim: break
    Q=torch.tensor(np.stack([q[s0[i]+j*400:s0[i]+(j+1)*400] for i,j in id]).astype('f')).to(D); Q=ema(Q) if HG else Q; w=Win(o,Q,N); w1=Win(o1,Q,1); U=torch.zeros(B,w.G,35,device=D); m=w.m*w.W; ar=torch.arange(m,device=D); w1.settle(U,5); S1=w1.S; cx=context(o,w,U,S1)
    for r in range(3):
        s_=torch.exp(torch.rand(m,device=D,generator=o.g)*np.log(1.5/.3)+np.log(.3)); sp=(s_[:,None,None]*mask(m,4)[:,:,None]*mask(m,3)[:,part][:,None]).clamp(max=2.2); z=torch.randn(m,N,w.k,35,device=D,generator=o.g)*w.free[:,None]; z[:,:,-4:]*=sp[:,None]; z[:,0]=0.; w.S=sub(S1,ar.repeat_interleave(N)); c,E=runx(w,U,rotxy(z,w.h,True)*SC_); y=score_cost(c); ok=(w.t0>0)&(y.max(1).values<.5)&(y[:,0]<.1); E=E*WV.sqrt(); buf.append((cx[ok].cpu(),(z.flatten(2)[...,35:])[ok].half().cpu(),(E[ok]*30).half().cpu(),torch.full((int(ok.sum()),),b*100+r))); tot+=int(ok.sum())
    if len(buf)>=30: torch.save([torch.cat([x[i] for x in buf]) for i in range(4)],f'{out}/{k}_{b:05d}.pt'); buf=[]; print(b,tot,f's {time.time()-t0:.0f}',flush=True)
if buf: torch.save([torch.cat([x[i] for x in buf]) for i in range(4)],f'{out}/{k}_{b:05d}_e.pt')
print('JOB_OK',tot)
