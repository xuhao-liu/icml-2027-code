"""unconditional G1 motion diffusion (x0 prediction, cosine schedule, patch transformer with RoPE), up to 1000 frames at 50 Hz"""
import sys,time,json,math,numpy as np,torch,torch.nn as nn,torch.nn.functional as F
sys.path.insert(0,'/data/private/user8/opensource/icml_exec_rate/pilot1')
from lib import *
ROOT='/data/private/user8/opensource/icml_exec_rate/gen/'; TM=1000; PT=4; CH=35
def enc(q):
    """[w,T,36] -> features [w,T,35]: joints, heading-frame xy velocity (m/s), height, yaw rate (rad/s), pitch, roll"""
    r,p,y=rpy(q2m(q[...,3:7])); y=unwrap(y); d=torch.zeros_like(q[...,:2]); d[:,:-1]=(q[:,1:,:2]-q[:,:-1,:2])*50; d[:,-1]=d[:,-2]; w=torch.zeros_like(y); w[:,:-1]=(y[:,1:]-y[:,:-1])*50; w[:,-1]=w[:,-2]; c,s=torch.cos(y),torch.sin(y); return torch.cat((q[...,7:],torch.stack((c*d[...,0]+s*d[...,1],-s*d[...,0]+c*d[...,1],q[...,2],w,p,r),-1)),-1)
def dec(x):
    """features -> qpos, starting at the origin with yaw 0"""
    y=torch.cat((torch.zeros_like(x[:,:1,32]),x[:,:-1,32].cumsum(1)*.02),1); c,s=torch.cos(y),torch.sin(y); v=torch.stack((c*x[...,29]-s*x[...,30],s*x[...,29]+c*x[...,30]),-1); p=torch.cat((torch.zeros_like(v[:,:1]),v[:,:-1].cumsum(1)*.02),1); return torch.cat((p,x[...,31:32],m2q(rot(x[...,34],x[...,33],y)),x[...,:29]),-1)
class Block(nn.Module):
    def __init__(s,d,h): super().__init__(); s.h=h; s.n1,s.n2=nn.LayerNorm(d,elementwise_affine=False),nn.LayerNorm(d,elementwise_affine=False); s.qkv=nn.Linear(d,3*d); s.o=nn.Linear(d,d); s.m=nn.Sequential(nn.Linear(d,4*d),nn.GELU(),nn.Linear(4*d,d)); s.a=nn.Linear(d,6*d); nn.init.zeros_(s.a.weight); nn.init.zeros_(s.a.bias)
    def forward(s,x,t,cs,mask):
        a,b,c,d,e,f=s.a(t)[:,None].chunk(6,-1); z=s.n1(x)*(1+a)+b; B,L,D=z.shape; q,k,v=s.qkv(z).view(B,L,3,s.h,D//s.h).permute(2,0,3,1,4); co,si=cs; ro=lambda u:u*co+torch.stack((-u[...,1::2],u[...,::2]),-1).flatten(-2)*si; z=F.scaled_dot_product_attention(ro(q),ro(k),v,attn_mask=mask); x=x+c*s.o(z.transpose(1,2).reshape(B,L,D)); return x+f*s.m(s.n2(x)*(1+d)+e)
class Net(nn.Module):
    def __init__(s,d=512,n=8,h=8): super().__init__(); s.d,s.h=d,h; s.i=nn.Linear(CH*PT,d); s.t=nn.Sequential(nn.Linear(256,d),nn.SiLU(),nn.Linear(d,d)); s.b=nn.ModuleList(Block(d,h) for _ in range(n)); s.n=nn.LayerNorm(d); s.o=nn.Linear(d,CH*PT); nn.init.zeros_(s.o.weight); nn.init.zeros_(s.o.bias)
    def forward(s,x,t,ok=None):
        B,T,_=x.shape; L=T//PT; z=s.i(x.reshape(B,L,-1)); f=torch.exp(-math.log(1e4)*torch.arange(128,device=x.device)/128); a=t[:,None]*1000*f; e=s.t(torch.cat((a.sin(),a.cos()),-1)); g=self_freq(L,s.d//s.h,x.device); m=None if ok is None else (ok[:,None,None,:]|torch.eye(L,dtype=torch.bool,device=x.device)[None,None])
        for b in s.b: z=b(z,e,g,m)
        return s.o(s.n(z)).reshape(B,T,CH)
def self_freq(L,d,dev): f=1/(1e4**(torch.arange(0,d,2,device=dev)/d)); a=torch.arange(L,device=dev)[:,None]*f; a=a.repeat_interleave(2,-1); return a.cos(),a.sin()
def alpha(t): return torch.cos((t*.996+.004)/1.004*math.pi/2)**2  # abar, t in [0,1]
if __name__=='__main__':
    D='cuda:0'; torch.manual_seed(0); steps=int(sys.argv[1]); BS=96; X=[];N_=[]
    for f in ('train.npz',):
        z=np.load(L+f); n=z['n']; s=np.cumsum(n)-n; Q=z['q']
        for i in np.flatnonzero(n>=300):
            x=Q[s[i]:s[i]+n[i]]; w,a,y,b=x[:,3:7].T
            if np.abs(2*(w*y-a*b)).max()<np.sin(np.pi/3): X.append(enc(torch.tensor(x[None].astype('f'))[:,:])[0]); N_.append(len(x))
    A=torch.cat(X); mu,sd=A.mean(0),A.std(0).clamp(min=.02); print('clips',len(X),'hours',round(len(A)/50/3600,2),flush=True); A=((A-mu)/sd).to(D); N_=torch.tensor(N_); S0=(N_.cumsum(0)-N_); pr=N_.float().clamp(max=3000); net=Net().to(D); ema=Net().to(D); ema.load_state_dict(net.state_dict()); opt=torch.optim.AdamW(net.parameters(),lr=2e-4,weight_decay=.01); print('params M',round(sum(p.numel() for p in net.parameters())/1e6,1)); t0=time.time(); H=0; env=np.load(L+'env.npz'); fk=E.FK(env,D); mu_,sd_=mu.to(D),sd.to(D)
    cn=torch.compile(net)
    for it in range(steps):
        for g in opt.param_groups: g['lr']=2e-4*min(1,it/1000)*(.5+.5*math.cos(math.pi*it/steps))+1e-6
        i=torch.multinomial(pr,BS,replacement=True); n=N_[i]; l=n.clamp(max=TM); st=(torch.rand(BS)*(n-l+1)).long().clamp(max=n-l); ix=(S0[i]+st)[:,None]+torch.minimum(torch.arange(TM)[None],l[:,None]-1); x=A[ix.to(D)]; ok=(torch.arange(TM)[None]<l[:,None]).to(D); t=torch.rand(BS,device=D); ab=alpha(t)[:,None,None]; e=torch.randn_like(x); y=ab.sqrt()*x+(1-ab).sqrt()*e
        with torch.autocast('cuda',dtype=torch.bfloat16): p=cn(y,t,ok[:,::PT])
        p=p.float(); w=ok[...,None].float(); l1=((p-x)**2*w).sum()/w.sum()/CH; dv=((p[:,1:]-p[:,:-1])-(x[:,1:]-x[:,:-1])); l2=(dv**2*w[:,1:]).sum()/w[:,1:].sum()/CH
        k=torch.randint(0,TM,(16,),device=D); a,b=[fk((u[:,k]*sd_+mu_)[...,:29].reshape(-1,29))[0] for u in(p,x)]; l3=((a-b)**2).sum(-1).mean(-1).view(BS,-1); l3=(l3*w[:,k,0]).mean()
        loss=l1+20*l2+2*l3; opt.zero_grad(set_to_none=True); loss.backward(); gn=nn.utils.clip_grad_norm_(net.parameters(),1.); opt.step(); H=.99*H+.01*float(l1) if it%10==0 and it else (float(l1) if it==0 else H)
        with torch.no_grad(): m=min(.9995,it/(it+100)); torch._foreach_lerp_(list(ema.parameters()),list(net.parameters()),1-m)
        if it%2000==0: print(it,'x0 mse',round(H,4),'dv',round(float(l2),5),'fk m^2',round(float(l3),5),'it/s',round((it+1)/(time.time()-t0),1),flush=True)
        if it%10000==9999 or it==steps-1: torch.save(dict(ema=ema.state_dict(),mu=mu,sd=sd,it=it),ROOT+'mdm.pt')
    print('JOB_OK')