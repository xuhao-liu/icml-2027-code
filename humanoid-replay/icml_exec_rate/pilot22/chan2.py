"""jointly calibrated channel: e(x) = (1-rho) e0 + sqrt(gam) x A(c) + |x| s (sqrt(phi) w_c + sqrt(1-phi) w); s, rho, gam from a head, fitted so that mean and variance of the COST of the offline draws are right.
A for training windows comes from the half network that did not see them. usage: chan2.py rd_dir net_all cr.pt rivals.pt out"""
import os,sys,glob,time; sys.path[:0]=['/data/private/user8/opensource/icml_exec_rate/pilot22','/data/private/user8/opensource/icml_exec_rate/pilot20']; import torch,torch.nn as nn,numpy as np
A_=sys.argv; sys.argv=['x','r','n','o']; from rn import RN,loadnet; from riv import MLP,order; sys.argv=A_
D='cuda:0'
class Head2(nn.Module):
    def __init__(s,C,h=384,o=3): super().__init__(); s.register_buffer('mu',torch.zeros(C+6)); s.register_buffer('sd',torch.ones(C+6)); s.f=nn.Sequential(nn.Linear(C+6,h),nn.SiLU(),nn.Dropout(.25),nn.Linear(h,h),nn.SiLU(),nn.Dropout(.25),nn.Linear(h,o)); nn.init.zeros_(s.f[-1].weight); nn.init.zeros_(s.f[-1].bias)
    def forward(s,c,st): z=s.f(((torch.cat((c,torch.log(st+1e-9)),1)-s.mu)/s.sd).clamp(-5,5)); return (z[:,0]-10.3).exp(),.3*torch.tanh(z[:,1]*.5+.2),(z[:,2]).exp() # s2 (m^2 per unit), rho at large |x|, gam
def stats(A,e0,Cw):
    """[w,6]: |e0|^2, tr AA'/140, tr (AA')^2/140^2, tr(A'A Cw)/140, e0'A'A e0/140, e0'Cw e0"""
    G=A@A.transpose(1,2); Ae=(A@e0[:,:,None])[:,:,0]; return torch.stack((e0.square().sum(1),G.diagonal(dim1=1,dim2=2).sum(1)/140,G.square().sum((1,2))/140**2,((A@Cw)*A).sum((1,2))/140,Ae.square().sum(1)/140,((e0@Cw)*e0).sum(1)),1)
def moments(st,p,x2,phi,C2,b=35.):
    J,T1,T2,X,q1,q2=st.unbind(1); s2,rh,ga=p; r=1-rh*x2/(b+x2); si=s2*(1-phi); m=J*r*r+x2*(ga*T1+s2); v=2*x2**2*(ga**2*T2+2*ga*si*X+si**2*C2)+4*x2*r*r*(ga*q1+si*q2)+4*x2**2*s2*phi*(ga*X+si*C2); return m,v
if __name__=='__main__':
    rd,netf,crf,rvf,out=sys.argv[1:6]; os.chdir('/data/private/user8/opensource/icml_exec_rate/pilot22'); P=[torch.load(f) for f in sorted(glob.glob(rd+'/*.pt'))]; c,X,E,g=[torch.cat([p[i] for p in P]) for i in range(4)]; del P; seg=g//100; te=seg%20==7; cg=c.to(D); half=(seg//20+seg)%2; t0=time.time(); phi=torch.load(crf)['phi']
    def bat(i): x,e=X[i].to(D).float(),E[i].to(D).float(); s=x[:,1:].std((1,2)); x=x-x.mean(1,keepdim=True); e=e-e.mean(1,keepdim=True); return cg[i.to(D)],x/s[:,None,None],e/s[:,None,None]
    def fit(tr,steps=8000,r=768):
        M=RN(c.shape[1],r).to(D); M.mu[:]=cg[tr.to(D)].mean(0); M.sd[:]=cg[tr.to(D)].std(0).clamp(min=1e-3); M.A0.data=loadnet(netf).A0.data.clone(); o=torch.optim.AdamW(M.parameters(),lr=1e-3,weight_decay=.05); sch=torch.optim.lr_scheduler.OneCycleLR(o,2e-3,total_steps=steps,pct_start=.05)
        for k in range(steps): i=tr[torch.randint(len(tr),(256,))]; cc,x,e=bat(i); l=(e-M.pred(cc,x)).square().sum()/e.square().sum(); o.zero_grad(); l.backward(); nn.utils.clip_grad_norm_(M.parameters(),1.); o.step(); sch.step()
        return M.eval()
    Ma=loadnet(netf); I0,I1=[torch.nonzero((half==h)&~te)[:,0] for h in (0,1)]; T=torch.nonzero(te)[:,0]; M0,M1=fit(I0),fit(I1); print('halves s',round(time.time()-t0),flush=True)
    with torch.no_grad():
        Cw=0;n=0
        for i in T.split(256): x,e=X[i].to(D).float()[:,1:],E[i].to(D).float()/30; q=(e[:,1:]-e[:,:1]-x@(Ma(cg[i.to(D)])/30))/x.norm(dim=2,keepdim=True); Cw=Cw+torch.einsum('wna,wnb->ab',q,q)
        Cw=Cw/Cw.trace(); C2=float(Cw.square().sum())
        def collect(M,ix):
            o=[]
            for i in ix.split(256): x,e=X[i].to(D).float()[:,1:],E[i].to(D).float()/30; A=M(cg[i.to(D)])/30; y=e[:,1:].square().sum(2); o.append(torch.cat((stats(A,e[:,0],Cw),x.square().sum(2).mean(1)[:,None],y.mean(1)[:,None],y.var(1)[:,None]),1))
            return torch.cat(o)
        S=torch.cat((collect(M0,I1),collect(M1,I0))); ix=torch.cat((I1,I0)).to(D); ST=collect(Ma,T); print('stats s',round(time.time()-t0),flush=True)
    H=Head2(c.shape[1]).to(D); z=torch.cat((cg[ix],torch.log(S[:,:6]+1e-9)),1); H.mu[:]=z.mean(0); H.sd[:]=z.std(0).clamp(min=1e-3); o=torch.optim.AdamW(H.parameters(),lr=1e-3,weight_decay=.1); N_=12000; sch=torch.optim.lr_scheduler.OneCycleLR(o,1e-3,total_steps=N_,pct_start=.05)
    def loss(ci,s): m,v=moments(s[:,:6],H(cg[ci],s[:,:6]),s[:,6],phi,C2); return (torch.log(m)-torch.log(s[:,7])).square().mean(),(torch.log(v)-torch.log(s[:,8])).square().mean(),(torch.log(m)-torch.log(s[:,7])).mean(),(torch.log(v)-torch.log(s[:,8])).mean()
    for k in range(N_):
        i=torch.randint(len(ix),(512,),device=D); a,b,_,_=loss(ix[i],S[i]); l=4*a+.25*b; o.zero_grad(); l.backward(); o.step(); sch.step()
        if k%3000==2999:
            H.eval()
            with torch.no_grad(): r=loss(T.to(D),ST); print(k+1,'held out: log-mean error rms %.3f bias %.3f, log-variance error rms %.3f bias %.3f'%(float(r[0])**.5,float(r[2]),float(r[1])**.5,float(r[3])),flush=True)
            H.train()
    H.eval()
    with torch.no_grad(): s2,rh,ga=H(cg[T.to(D)],ST[:,:6]); print('medians: noise cm^2 per unit',1e4*float(s2.median()),'rho',float(rh.median()),'gam',float(ga.median()))
    torch.save(dict(Cw=Cw.cpu(),head=H.state_dict(),phi=phi,C=c.shape[1]),out)
    # held-out windows: best of N from the 39 real draws against the model and the rivals
    rv=torch.load(rvf); R2,R3=MLP(rv['C'],2).to(D),MLP(rv['C'],3).to(D); R2.load_state_dict(rv['two']); R3.load_state_dict(rv['curve']); R2.eval(); R3.eval(); Ns=[1,2,4,8,16,32]; lw,Vw=torch.linalg.eigh(Cw); Lw=(Vw*lw.clamp(min=0).sqrt()).T; res={k:[] for k in ('meas','model','two','curve')}
    with torch.no_grad():
        nn_=torch.log2(torch.tensor(Ns,dtype=torch.float,device=D))
        for j in torch.arange(len(T)).split(64):
            i=T[j]; ci=cg[i.to(D)]; x,e=X[i].to(D).float()[:,1:],E[i].to(D).float()/30; st=ST[j.to(D)]; J0,x2=st[:,0],st[:,6]; W=len(i); res['meas'].append(order(e[:,1:].square().sum(2),Ns)); A=Ma(ci)/30; s2,rh,ga=H(ci,st[:,:6]); y=[]
            for r in range(8): u=torch.randn(W,256,140,device=D); u=u/140**.5*x2.sqrt()[:,None,None]; nx=u.norm(dim=2,keepdim=True); mu=e[:,0]*(1-rh*x2/(35+x2))[:,None]+(torch.randn(W,420,device=D)@Lw)*(s2*phi*x2).sqrt()[:,None]; y.append(order((mu[:,None]+(u@A)*ga.sqrt()[:,None,None]+(torch.randn(W,256,420,device=D)@Lw)*nx*(s2*(1-phi)).sqrt()[:,None,None]).square().sum(2),Ns))
            res['model'].append(torch.stack(y).mean(0)); p=R2(ci,J0,x2); m_=p[:,0]+torch.log(J0+1e-5)+rv['bias']; q=(torch.randn(W,16,512,device=D)*p[:,1].exp()[:,None,None]+m_[:,None,None]+rv['tau']*torch.randn(W,16,1,device=D)).exp(); res['two'].append(torch.stack([order(q[:,k],Ns) for k in range(16)]).mean(0)); p=R3(ci,J0,x2); res['curve'].append((J0[:,None]*torch.exp(p[:,:1]+p[:,1:2]*nn_+p[:,2:]*nn_*nn_/5)).double())
    R={k:torch.cat(v) for k,v in res.items()}; print('held-out windows',len(T),'N',Ns)
    for k in ('model','two','curve'): print(f'  {k:6s} pooled ratio',' '.join(f'{x:.3f}' for x in (R[k].mean(0)/R['meas'].mean(0)).tolist()),'| per window mean |log error|',' '.join(f'{x:.3f}' for x in torch.log(R[k]/R['meas']).abs().mean(0).tolist()))
    print('JOB_OK')
