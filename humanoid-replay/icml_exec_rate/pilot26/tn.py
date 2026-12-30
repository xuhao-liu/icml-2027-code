"""response network: A(ctx) = A0 + W1 diag(g(ctx)) W2, error change = edit @ A(ctx). trained on both motion sources. usage: tn.py out steps rank share(of each batch from the second source) dir1 dir2"""
import sys,glob,time,torch,torch.nn as nn,numpy as np
D='cuda:0'
class RN(nn.Module):
    def __init__(s,C,r=512,h=1024,p=.1,I=280):
        super().__init__(); s.register_buffer('mu',torch.zeros(C)); s.register_buffer('sd',torch.ones(C)); s.f=nn.Sequential(nn.Linear(C,h),nn.SiLU(),nn.Dropout(p),nn.Linear(h,h),nn.SiLU(),nn.Dropout(p),nn.Linear(h,r)); s.A0=nn.Parameter(torch.zeros(I,420)); s.W1=nn.Parameter(torch.randn(I,r)/I**.5); s.W2=nn.Parameter(torch.randn(r,420)*.02/r**.5); nn.init.zeros_(s.f[-1].weight); nn.init.ones_(s.f[-1].bias); s.C,s.r=C,r
    def gate(s,c): return s.f(((c-s.mu)/s.sd).clamp(-5,5))
    def forward(s,c): return s.A0+(s.W1[None]*s.gate(c)[:,None])@s.W2 # [w,140,420]
    def pred(s,c,X): return X@s.A0+((X@s.W1)*s.gate(c)[:,None])@s.W2
def loadnet(f): z=torch.load(f); M=RN(z['C'],z['r']).to(D); M.load_state_dict(z['net']); return M.eval()
if __name__=='__main__':
    out,steps,r,sh=sys.argv[1],int(sys.argv[2]),int(sys.argv[3]),float(sys.argv[4]); R=[]
    for d in sys.argv[5:7]:
        P=[torch.load(f) for f in sorted(glob.glob(d+'/*.pt'))]; R.append([torch.cat([p[i] for p in P]) for i in range(4)]); del P
    n1=len(R[0][0]); src=torch.cat([torch.full((len(x[0]),),j) for j,x in enumerate(R)]); c,X,E,g=[torch.cat([x[i] for x in R]) for i in range(4)]; del R; seg=g//100; u=torch.unique(seg); te_=torch.isin(seg,u[u%20==7]); T1,T2=[torch.nonzero(~te_&(src==j))[:,0] for j in (0,1)]; H1,H2=[torch.nonzero(te_&(src==j))[:,0] for j in (0,1)]; print('train windows by source',len(T1),len(T2),'held out',len(H1),len(H2),flush=True); torch.manual_seed(0)
    cg=c.to(D); M=RN(c.shape[1],r).to(D); tr=torch.cat((T1,T2)); M.mu[:]=cg[tr.to(D)].mean(0); M.sd[:]=cg[tr.to(D)].std(0).clamp(min=1e-3); A=torch.load('/data/private/user8/opensource/icml_exec_rate/pilot20/j0.pt')['A'].to(D)[4*35:]; M.A0.data=A*30; o=torch.optim.AdamW(M.parameters(),lr=1e-3,weight_decay=.05); sch=torch.optim.lr_scheduler.OneCycleLR(o,2e-3,total_steps=steps,pct_start=.05); n2=int(256*sh)
    def bat(i): x,e=X[i].to(D).float(),E[i].to(D).float(); s=x[:,1:].std((1,2)).clamp(min=.05); x=x-x.mean(1,keepdim=True); e=e-e.mean(1,keepdim=True); return cg[i.to(D)],x/s[:,None,None],e/s[:,None,None]
    def ev(f,te):
        a=b=0
        for i in te.split(256): C,x,e=bat(i); a+=float((e-f(C,x)).square().sum()); b+=float(e.square().sum())
        return f'{1-a/b:.3f}'
    for old in sys.argv[7:]:
        N_=loadnet(old)
        with torch.no_grad(): print('explained share, held out by source:',old,ev(N_.pred,H1),ev(N_.pred,H2),flush=True)
    t0=time.time()
    for k in range(steps):
        i=torch.cat((T1[torch.randint(len(T1),(256-n2,))],T2[torch.randint(len(T2),(n2,))])); C,x,e=bat(i); l=(e-M.pred(C,x)).square().sum()/e.square().sum(); o.zero_grad(); l.backward(); nn.utils.clip_grad_norm_(M.parameters(),1.); o.step(); sch.step()
        if k%2000==1999:
            M.eval()
            with torch.no_grad(): print(k+1,f'train {1-float(l):.3f} held out by source',ev(M.pred,H1),ev(M.pred,H2),f's {time.time()-t0:.0f}',flush=True)
            M.train()
    torch.save(dict(net=M.state_dict(),C=c.shape[1],r=r),out); print('JOB_OK')
