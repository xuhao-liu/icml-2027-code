"""rival forecasters trained on the same offline draws, without any response matrix. usage: riv.py rd_dir out
 R2 two moments: log cost of a draw = m(c,J0,spread) + window effect + spread sigma(c,J0,spread) (lognormal)
 R3 scalar curve: log(cost of best of N / J0) = a + b n + c n^2, n = log2 N, coefficients from (c,J0,spread), fitted on N = 1..32"""
import os,sys,glob; os.chdir('/data/private/user8/opensource/icml_exec_rate/pilot22'); import torch,torch.nn as nn,numpy as np
D='cuda:0'
class MLP(nn.Module):
    def __init__(s,C,o,h=512): super().__init__(); s.register_buffer('mu',torch.zeros(C+2)); s.register_buffer('sd',torch.ones(C+2)); s.f=nn.Sequential(nn.Linear(C+2,h),nn.SiLU(),nn.Dropout(.2),nn.Linear(h,h),nn.SiLU(),nn.Dropout(.2),nn.Linear(h,o))
    def forward(s,c,J0,x2): z=torch.cat((c,torch.log(J0+1e-5)[:,None],torch.log(x2+1e-3)[:,None]),1); return s.f(((z-s.mu)/s.sd).clamp(-5,5))
def order(y,Ns):
    s=y.sort(1).values.double(); K=y.shape[1]; k=torch.arange(K,device=y.device,dtype=torch.double); L=lambda v:torch.lgamma(torch.as_tensor(v,dtype=torch.double,device=y.device)); o=[]
    for N in Ns: lg=L(K-k)-L((K-k-N+1).clamp(min=.5))-(L(K+1.)-L(K-N+1.)); o.append((s*torch.where(k<=K-N,(lg+np.log(N)).exp(),torch.zeros_like(k))).sum(1))
    return torch.stack(o,1)
if __name__=='__main__':
    c,J,X2,Y,g=[],[],[],[],[]
    for f in sorted(glob.glob(sys.argv[1]+'/*.pt')): z=torch.load(f); e=z[2].float()/30; c.append(z[0]); J.append(e[:,0].square().sum(1)); Y.append(e[:,1:].square().sum(2)); X2.append(z[1].float()[:,1:].square().sum(2).mean(1)); g.append(z[3]//100)
    c,J,X2,Y,g=[torch.cat(a).to(D) for a in (c,J,X2,Y,g)]; te=g%20==7; tr=torch.nonzero(~te)[:,0]; tt=torch.nonzero(te)[:,0]; ly=torch.log(Y+1e-6); Ns=[1,2,4,8,16,32]; n=torch.log2(torch.tensor(Ns,dtype=torch.float,device=D)); B=torch.log(order(Y,Ns).float()/J[:,None]); out={}
    for nm,o_ in (('two',2),('curve',3)):
        torch.manual_seed(0); M=MLP(c.shape[1],o_).to(D); z=torch.cat((c,torch.log(J+1e-5)[:,None],torch.log(X2+1e-3)[:,None]),1)[tr]; M.mu[:]=z.mean(0); M.sd[:]=z.std(0).clamp(min=1e-3); op=torch.optim.AdamW(M.parameters(),lr=1e-3,weight_decay=.05); T=8000; sch=torch.optim.lr_scheduler.OneCycleLR(op,1e-3,total_steps=T,pct_start=.05)
        def loss(i):
            p=M(c[i],J[i],X2[i])
            if nm=='two': m=ly[i].mean(1); v=ly[i].std(1); return ((p[:,0]+torch.log(J[i]+1e-5)-m).square()+(p[:,1]-torch.log(v+1e-3)).square()).mean()
            return (p[:,:1]+p[:,1:2]*n+p[:,2:]*n*n/5-B[i]).square().mean()
        for k in range(T): i=tr[torch.randint(len(tr),(512,),device=D)]; l=loss(i); op.zero_grad(); l.backward(); op.step(); sch.step()
        M.eval()
        with torch.no_grad():
            print(nm,'held-out loss',float(loss(tt)),flush=True); out[nm]=M.state_dict()
            if nm=='two': r=ly[tt].mean(1)-M(c[tt],J[tt],X2[tt])[:,0]-torch.log(J[tt]+1e-5); out['tau']=float(r.std()); out['bias']=float(r.mean())
    out['C']=c.shape[1]; torch.save(out,sys.argv[2]); print('tau',out['tau'],'bias',out['bias'],'JOB_OK')
