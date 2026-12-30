"""the channel model of a tracker: response A(c) (mean) and noise power per unit |x|^2, s(c) (cross-fitted), noise directions Cw. usage: chan.py rd_dir net_all out [hidden]
stage 1: two half networks (odd / even segments); stage 2: a head for log noise power trained on the residuals of the half that did not see the window; held-out segments (every 20th) check both"""
import os,sys,glob,time; sys.path[:0]=['/data/private/user8/opensource/icml_exec_rate/pilot20']; import torch,torch.nn as nn,numpy as np
from rn import RN,loadnet
D='cuda:0'; rd,netf,out=sys.argv[1:4]; os.chdir('/data/private/user8/opensource/icml_exec_rate/pilot22')
class Head(nn.Module):
    def __init__(s,C,h=256): super().__init__(); s.register_buffer('mu',torch.zeros(C+1)); s.register_buffer('sd',torch.ones(C+1)); s.f=nn.Sequential(nn.Linear(C+1,h),nn.SiLU(),nn.Dropout(.3),nn.Linear(h,h),nn.SiLU(),nn.Dropout(.3),nn.Linear(h,1))
    def forward(s,c,J0): x=torch.cat((c,torch.log(J0+1e-5)[:,None]),1); return s.f(((x-s.mu)/s.sd).clamp(-5,5))[:,0]
if __name__=='__main__':
    P=[torch.load(f) for f in sorted(glob.glob(rd+'/*.pt'))]; c,X,E,g=[torch.cat([p[i] for p in P]) for i in range(4)]; seg=g//100; te=seg%20==7; cg=c.to(D); t0=time.time(); half=(seg//20+seg)%2
    def bat(i): x,e=X[i].to(D).float(),E[i].to(D).float(); s=x[:,1:].std((1,2)); x=x-x.mean(1,keepdim=True); e=e-e.mean(1,keepdim=True); return cg[i.to(D)],x/s[:,None,None],e/s[:,None,None]
    def fit(tr,steps=6000,r=768):
        M=RN(c.shape[1],r).to(D); M.mu[:]=cg[tr.to(D)].mean(0); M.sd[:]=cg[tr.to(D)].std(0).clamp(min=1e-3); M.A0.data=loadnet(netf).A0.data.clone(); o=torch.optim.AdamW(M.parameters(),lr=1e-3,weight_decay=.05); sch=torch.optim.lr_scheduler.OneCycleLR(o,2e-3,total_steps=steps,pct_start=.05)
        for k in range(steps): i=tr[torch.randint(len(tr),(256,))]; cc,x,e=bat(i); l=(e-M.pred(cc,x)).square().sum()/e.square().sum(); o.zero_grad(); l.backward(); nn.utils.clip_grad_norm_(M.parameters(),1.); o.step(); sch.step()
        return M.eval()
    @torch.no_grad()
    def resid(M,ix):
        a=[];J=[];Cw=0;n=0
        for i in ix.split(256): x,e=X[i].to(D).float()[:,1:],E[i].to(D).float()/30; d=e[:,1:]-e[:,:1]-x@(M(cg[i.to(D)])/30); q=d/x.norm(dim=2,keepdim=True); a.append(q.square().sum(2).mean(1)); J.append(e[:,0].square().sum(1)); Cw=Cw+torch.einsum('wna,wnb->ab',q,q); n+=len(i)*q.shape[1]
        return torch.cat(a),torch.cat(J),Cw/n
    I0,I1=[torch.nonzero((half==h)&~te)[:,0] for h in (0,1)]; M0,M1=fit(I0),fit(I1); r1,j1,_=resid(M0,I1); r0,j0,_=resid(M1,I0); ix=torch.cat((I0,I1)).to(D); y=torch.log(torch.cat((r0,r1))); J=torch.cat((j0,j1)); print('half networks done s',round(time.time()-t0),'mean noise cm^2 per unit',1e4*float(y.exp().mean()),flush=True)
    Hd=Head(c.shape[1]).to(D); z=torch.cat((cg[ix],torch.log(J+1e-5)[:,None]),1); Hd.mu[:]=z.mean(0); Hd.sd[:]=z.std(0).clamp(min=1e-3); o=torch.optim.AdamW(Hd.parameters(),lr=1e-3,weight_decay=.1); T=torch.nonzero(te)[:,0]; Ma=loadnet(netf); rt,jt,Cw=resid(Ma,T); off=float(y.mean()); best=(9e9,None)
    for k in range(4000):
        i=torch.randint(len(ix),(512,),device=D); p=Hd(cg[ix[i]],J[i])+off; l=(p-y[i]).square().mean(); o.zero_grad(); l.backward(); o.step()
        if k%500==499:
            Hd.eval()
            with torch.no_grad(): p=Hd(cg[T.to(D)],jt)+off; v=torch.log(rt); print(k+1,f'held-out log-noise R2 {1-float((p-v).square().mean()/v.var()):.3f}, bias {float((v-p).mean()):.3f}',flush=True)
            Hd.train()
    Hd.eval()
    with torch.no_grad(): p=(Hd(cg[T.to(D)],jt)+off).exp(); cal=float(rt.mean()/p.mean()) # one constant: the full network against the half networks
    print('constant for the full network',round(cal,3),'held-out noise by predicted quintile: predicted',[round(1e4*float(p[a].mean()*cal),3) for a in p.argsort().chunk(5)],'measured',[round(1e4*float(rt[a].mean()),3) for a in p.argsort().chunk(5)])
    torch.save(dict(Cw=(Cw/Cw.trace()).cpu(),head=Hd.state_dict(),off=off,cal=cal,C=c.shape[1]),out); print('JOB_OK')
