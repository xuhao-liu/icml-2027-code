"""response network A(c) and correction network x(c) (knots b+2..b+5, which the tracker has not read yet), trained through A. usage: learn.py out steps_resp steps_pol lam(1e-4 m^2) prefixes(comma) [fraction] [use old unedited data 0/1]"""
import os,sys,glob,time; sys.path[:0]=['/data/private/user8/opensource/icml_exec_rate/pilot20','/data/private/user8/opensource/icml_exec_rate/pilot21']; import torch,torch.nn as nn,numpy as np
from rj_net import RN
D='cuda:0'; IX=slice(4*35,8*35)
class Pi(nn.Module):
    def __init__(s,C,h=1024,p=.2): super().__init__(); s.register_buffer('mu',torch.zeros(C)); s.register_buffer('sd',torch.ones(C)); s.f=nn.Sequential(nn.Linear(C,h),nn.SiLU(),nn.Dropout(p),nn.Linear(h,h),nn.SiLU(),nn.Dropout(p),nn.Linear(h,h),nn.SiLU(),nn.Dropout(p),nn.Linear(h,140)); nn.init.zeros_(s.f[-1].weight); nn.init.zeros_(s.f[-1].bias)
    def forward(s,x): return s.f(((x-s.mu)/s.sd).clamp(-5,5))
if __name__=='__main__':
    out,s1,s2=sys.argv[1],int(sys.argv[2]),int(sys.argv[3]); lam=float(sys.argv[4])*1e-4; pre=sys.argv[5].split(','); fr=float(sys.argv[6]) if len(sys.argv)>6 else 1.; old=int(sys.argv[7]) if len(sys.argv)>7 else 1; P=[]
    for f in sorted(glob.glob('d/*.pt')):
        if any(os.path.basename(f).startswith(p) for p in pre): z=torch.load(f); P.append((z[0],z[1],z[2],z[3]//100+10000*(1+pre.index([p for p in pre if os.path.basename(f).startswith(p)][0]))))
    if old:
        for f in sorted(glob.glob('../pilot20/jd/*.pt')): z=torch.load(f); ok=z[3]%100==0; P.append((torch.cat((z[0][ok],torch.zeros(int(ok.sum()),280)),1),z[1][ok],z[2][ok],z[3][ok]//100))
    c,X,E,g=[torch.cat([p[i] for p in P]) for i in range(4)]; del P; te=g%20==7; u=torch.unique(g[~te]); u=u[torch.randperm(len(u),generator=torch.Generator().manual_seed(1))][:max(1,round(fr*len(u)))]; tr=torch.nonzero(torch.isin(g,u))[:,0]; tt=torch.nonzero(te)[:,0]; print('windows',len(c),'train',len(tr),'held out',len(tt),flush=True); C=c.shape[1]; cg=c.to(D); e0=E[:,0].to(D).float()/30; torch.manual_seed(0); t0=time.time(); trg=tr.to(D); ttg=tt.to(D)
    M=RN(C,1024,I=280).to(D); M.mu[:]=cg[trg].mean(0); M.sd[:]=cg[trg].std(0).clamp(min=1e-3); M.A0.data=torch.load('../pilot20/j0.pt')['A'].to(D)[4*35:]*30; o=torch.optim.AdamW(M.parameters(),lr=1e-3,weight_decay=.05); sch=torch.optim.lr_scheduler.OneCycleLR(o,2e-3,total_steps=s1,pct_start=.05)
    def bat(i): x,e=X[i].to(D).float(),E[i].to(D).float(); s=x[:,1:].std((1,2)).clamp(min=.05); x=x-x.mean(1,keepdim=True); e=e-e.mean(1,keepdim=True); return cg[i.to(D)],x/s[:,None,None],e/s[:,None,None]
    for k in range(s1):
        i=tr[torch.randint(len(tr),(256,))]; cc,x,e=bat(i); l=(e-M.pred(cc,x)).square().sum()/e.square().sum(); o.zero_grad(); l.backward(); nn.utils.clip_grad_norm_(M.parameters(),1.); o.step(); sch.step()
        if k%4000==3999 or k==s1-1:
            M.eval(); a=b=0
            with torch.no_grad():
                for i in tt.split(256): cc,x,e=bat(i); a+=float((e-M.pred(cc,x)).square().sum()); b+=float(e.square().sum())
            M.train(); print(f'response {k+1} train {1-float(l):.3f} held-out {1-a/b:.3f} s {time.time()-t0:.0f}',flush=True)
    M.eval(); N=Pi(C).to(D); N.mu[:]=M.mu; N.sd[:]=M.sd; o=torch.optim.AdamW(N.parameters(),lr=1e-3,weight_decay=.1); sch=torch.optim.lr_scheduler.OneCycleLR(o,1e-3,total_steps=s2,pct_start=.05); I=torch.eye(140,device=D)
    for k in range(s2):
        i=trg[torch.randint(len(trg),(1024,),device=D)]
        with torch.no_grad(): A=M(cg[i])[:,IX]/30
        w=1/(e0[i].square().sum(1)+.003); x=N(cg[i]); l=(w*((e0[i]+(x[:,None]@A)[:,0]).square().sum(1)+lam*x.square().sum(1))).mean(); o.zero_grad(); l.backward(); nn.utils.clip_grad_norm_(N.parameters(),1.); o.step(); sch.step()
        if k%2000==1999 or k==s2-1:
            N.eval(); a=[0.]*4
            with torch.no_grad():
                for i in ttg.split(512): A=M(cg[i])[:,IX]/30; x=N(cg[i]); y=(x[:,None]@A)[:,0]; xs=-torch.linalg.solve(A@A.transpose(1,2)+lam*I,A@e0[i][:,:,None]); ys=(xs.transpose(1,2)@A)[:,0]; a[0]+=float(e0[i].square().sum()); a[1]+=float((e0[i]+y).square().sum()); a[2]+=float((e0[i]+ys).square().sum()); a[3]+=float(x.square().sum())
            N.train(); n=len(ttg); print(f'policy {k+1} loss {float(l):.3f} held-out cost cm^2 under the response: start {a[0]/n*1e4:.1f}, network {a[1]/n*1e4:.1f}, step from the measured error {a[2]/n*1e4:.1f}, rms edit {(a[3]/n)**.5:.2f} s {time.time()-t0:.0f}',flush=True)
    torch.save(dict(resp=M.state_dict(),pi=N.state_dict(),C=C,r=1024,lam=lam),out); print('JOB_OK')
