"""offline draws on the training part of the second motion source, for the channel: iid spreads around none / one / two damped steps (dir rx) and spreads differing by body part and knot (dir sx). usage: gx.py     env TRK=h"""
import os,sys,time; P_='/data/private/user8/opensource/icml_exec_rate/'; cwd=os.getcwd(); sys.path[:0]=[P_+'pilot20',P_+'pilot11']; os.chdir(P_+'pilot22'); HG=os.environ.get('TRK')=='h'; A_=sys.argv; sys.argv=['x','r','n','o']
from gd import *
sys.argv=A_
if HG: from hg import HTTC as TTC,ema
h='h' if HG else ''; zz=np.load('/home/user8/borderline_run_storage/rejoin_learn_20261222/ht640.npz',allow_pickle=True); n=zz['n']; s0=np.cumsum(n)-n; q=zz['q']; ok_=lambda x:np.abs(2*(x[:,3]*x[:,5]-x[:,4]*x[:,6])).max()<np.sin(np.pi/3); rg=np.random.default_rng(3); O=[]
for i in np.load(cwd+'/train_idx.npy'):
    of=int(rg.integers(0,n[i]-404)) if n[i]<805 else int(rg.integers(0,400)); O+=[(i,of+k*400) for k in range((n[i]-5-of)//400) if ok_(q[s0[i]+of+k*400:s0[i]+of+(k+1)*400])]
O=np.array(O); rg.shuffle(O); B=10; N=40; o=TTC(B*20*N); o1=TTC(B*20); o.g.manual_seed(7000); A=torch.load(P_+'pilot20/a0.pt')['A'].to(D); t0=time.time(); buf={'rx':[],'sx':[]}; part=torch.zeros(35,dtype=torch.long,device=D); part[6:18]=1; part[18:]=2; print('pieces',len(O),flush=True)
def mask(m,c): a=torch.exp(.5*torch.randn(m,c,device=D,generator=o.g)); on=torch.rand(m,c,device=D,generator=o.g)<.75; on[torch.arange(m,device=D),torch.randint(c,(m,),device=D,generator=o.g)]=True; return a*on
for b in range(len(O)//B):
    id=O[b*B:(b+1)*B]; Q=torch.tensor(np.stack([q[s0[i]+j:s0[i]+j+400] for i,j in id]).astype('f')).to(D); Q=ema(Q) if HG else Q; w=Win(o,Q,N); w1=Win(o1,Q,1); U=torch.zeros(B,w.G,35,device=D); m=w.m*w.W; ar=torch.arange(m,device=D); w1.settle(U,5)
    def draw(z,lim,d,r):
        w.S=sub(S1,ar.repeat_interleave(N)); c,E=runx(w,U,rotxy(z,w.h,True)*SC_); y=score_cost(c); ok=(w.t0>0)&(y.max(1).values<lim)&(y[:,0]<.1); E=E*WV.sqrt(); buf[d].append((cx[ok].cpu(),(z.flatten(2)[...,35:])[ok].half().cpu(),(E[ok]*30).half().cpu(),torch.full((int(ok.sum()),),(10000+b)*100+r))); return E
    S1=w1.S; cx=context(o,w,U,S1)
    for r in range(3): s_=torch.exp(torch.rand(m,device=D,generator=o.g)*np.log(1.5/.3)+np.log(.3)); sp=(s_[:,None,None]*mask(m,4)[:,:,None]*mask(m,3)[:,part][:,None]).clamp(max=2.2); z=torch.randn(m,N,w.k,35,device=D,generator=o.g)*w.free[:,None]; z[:,:,-4:]*=sp[:,None]; z[:,0]=0.; draw(z,.5,'sx',r)
    for r in range(3):
        S1=w1.S; cx=context(o,w,U,S1); s_=torch.exp(torch.rand(m,device=D,generator=o.g)*np.log(1/.3)+np.log(.3)); z=s_[:,None,None,None]*torch.randn(m,N,w.k,35,device=D,generator=o.g)*w.free[:,None]; z[:,0]=0.; E=draw(z,.3,'rx',r+5)
        if r<2: st=.3*(r+1)*torch.randn(B,w.G,35,device=D,generator=o.g)*SC_; U=st; w1.settle(U,4)
    if b%10==9 or b==len(O)//B-1:
        for d in buf:
            if buf[d]: torch.save([torch.cat([x[i] for x in buf[d]]) for i in range(4)],f'{cwd}/{d}{h}/{b:05d}.pt'); buf[d]=[]
        print(b,f's {time.time()-t0:.0f}',flush=True)
print('JOB_OK')
