"""can the correction be predicted without any rollout? a network maps the context (reference around the window + state at its start) to the edit of 8 knots, trained through the learned response:
min E |e + x(ctx) A(ctx)|^2 + lam |x|^2.  Held-out segments. usage: am.py out steps lam(1e-4 m^2) [ctx mask: full|ref]"""
import sys,glob,time,torch,torch.nn as nn,numpy as np
from rj_net import loadnet
D='cuda:0'; out,steps,lam=sys.argv[1],int(sys.argv[2]),float(sys.argv[3])*1e-4; mask=sys.argv[4] if len(sys.argv)>4 else 'full'
import os
if not os.path.exists('ce.pt'):
    P=[]
    for f in sorted(glob.glob('jd/*.pt')): z=torch.load(f); P.append((z[0],z[2][:,0].float()/30,z[3]))
    torch.save([torch.cat([p[i] for p in P]) for i in range(3)],'ce.pt')
c,e,g=torch.load('ce.pt'); seg=g//100; te=(seg%20==7); print('windows',len(c),'held out',int(te.sum()),flush=True); M=loadnet('rj2.pt'); c,e=c.to(D),e.to(D); r0=(g%100==0).to(D); te=te.to(D); NREF=c.shape[1]-(42+29+3+3+3+3+29)
class Net(nn.Module):
    def __init__(s,C,h=1024,p=.2): super().__init__(); s.register_buffer('mu',torch.zeros(C)); s.register_buffer('sd',torch.ones(C)); s.f=nn.Sequential(nn.Linear(C,h),nn.SiLU(),nn.Dropout(p),nn.Linear(h,h),nn.SiLU(),nn.Dropout(p),nn.Linear(h,h),nn.SiLU(),nn.Dropout(p),nn.Linear(h,280)); nn.init.zeros_(s.f[-1].weight); nn.init.zeros_(s.f[-1].bias)
    def forward(s,x): return s.f(((x-s.mu)/s.sd).clamp(-5,5))
if __name__=='__main__':
    if mask=='ref': c=torch.cat((c[:,:NREF],torch.zeros_like(c[:,NREF:])),1)
    torch.manual_seed(0); N=Net(c.shape[1]).to(D); tr=torch.nonzero(~te)[:,0]; tt=torch.nonzero(te)[:,0]; N.mu[:]=c[tr].mean(0); N.sd[:]=c[tr].std(0).clamp(min=1e-3); o=torch.optim.AdamW(N.parameters(),lr=1e-3,weight_decay=.1); sch=torch.optim.lr_scheduler.OneCycleLR(o,1e-3,total_steps=steps,pct_start=.05); t0=time.time()
    def ev():
        N.eval(); a=[0.]*4
        with torch.no_grad():
            for i in tt[r0[tt]].split(512):
                A=M(c[i])/30; x=N(c[i]); y=(x[:,None]@A)[:,0]; H=A@A.transpose(1,2)+lam*torch.eye(280,device=D); xs=-torch.linalg.solve(H,A@e[i][:,:,None]); ys=(xs.transpose(1,2)@A)[:,0]; a[0]+=float(e[i].square().sum()); a[1]+=float((e[i]+y).square().sum()); a[2]+=float((e[i]+ys).square().sum()); a[3]+=float(x.square().sum())
        n=int(r0[tt].sum()); N.train(); return f'held-out windows of unedited motions, cost cm^2 under the learned response: start {a[0]/n*1e4:.1f}, network without rollouts {a[1]/n*1e4:.1f}, step from the measured error {a[2]/n*1e4:.1f}; rms edit {(a[3]/n)**.5:.2f}'
    for k in range(steps):
        i=tr[torch.randint(len(tr),(1024,),device=D)]
        with torch.no_grad(): A=M(c[i])/30
        w=1/(e[i].square().sum(1)+.003); x=N(c[i]); l=(w*((e[i]+(x[:,None]@A)[:,0]).square().sum(1)+lam*x.square().sum(1))).mean(); o.zero_grad(); l.backward(); nn.utils.clip_grad_norm_(N.parameters(),1.); o.step(); sch.step()
        if k%1000==999: print(k+1,f'loss {float(l):.3f}',ev(),f's {time.time()-t0:.0f}',flush=True)
    torch.save(dict(net=N.state_dict(),C=c.shape[1],mask=mask),out); print('JOB_OK')
