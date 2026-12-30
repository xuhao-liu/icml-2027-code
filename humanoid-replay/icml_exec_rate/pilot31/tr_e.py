"""predictor of the signed error of the unedited command from the command alone: residual convolutions over the windows of a motion (receptive field +-20 windows), output = start-reset error [420] and offset in the heading frame [2]. usage: tr_e.py out steps dir[,dir]"""
import sys,os,glob,time,torch,torch.nn as nn
D='cuda:0'
class PE(nn.Module):
    def __init__(s,C=924,h=1024,n=6,p=.1):
        super().__init__(); s.cfg=dict(C=C,h=h,n=n,p=p); s.register_buffer('mu',torch.zeros(C)); s.register_buffer('sd',torch.ones(C)); s.register_buffer('ys',torch.ones(422)); s.i=nn.Linear(C,h); s.c=nn.ModuleList(nn.Conv1d(h,h,5,padding=2*d,dilation=d,groups=8) for d in (1,2,4,1,2,1)[:n]); s.n1=nn.ModuleList(nn.LayerNorm(h) for _ in range(n)); s.n2=nn.ModuleList(nn.LayerNorm(h) for _ in range(n)); s.f=nn.ModuleList(nn.Sequential(nn.Linear(h,2*h),nn.SiLU(),nn.Dropout(p),nn.Linear(2*h,h)) for _ in range(n)); s.o=nn.Linear(h,422); nn.init.zeros_(s.o.weight); nn.init.zeros_(s.o.bias)
    def forward(s,x):
        """x [B,W,924] -> error [B,W,420], offset [B,W,2]"""
        z=s.i(((x-s.mu)/s.sd).clamp(-5,5))
        for c,a,b,f in zip(s.c,s.n1,s.n2,s.f): z=z+c(a(z).transpose(1,2)).transpose(1,2); z=z+f(b(z))
        y=s.o(z)*s.ys; return y[...,:420],y[...,420:]
def loade(f): z=torch.load(f,map_location=D); M=PE(**z['cfg']).to(D); M.load_state_dict(z['net']); return M.eval()
if __name__=='__main__':
    out,steps=sys.argv[1],int(sys.argv[2]); P=[torch.load(f) for d in sys.argv[3].split(',') for f in sorted(glob.glob(d+'/*.pt'))]; X,Y,O,B_,fid=[torch.cat([p[i] for p in P]) for i in range(5)]; del P; te=(fid%1000)%20==7; va=(fid%1000)%20==13; tr=torch.nonzero(~te&~va)[:,0]; te=torch.nonzero(te)[:,0][:3000]; va=torch.nonzero(va)[:,0][:2000]; print('pieces',len(X),'windows',X.shape[1],'train',len(tr),'held out',len(te),flush=True); torch.manual_seed(0); X=X.to(D); Y=Y.to(D); O=O.to(D); B_=B_.to(D)
    M=PE().to(D); i=tr[torch.randperm(len(tr))[:2000]].to(D); f=X[i].float().flatten(0,1); M.mu[:]=f.mean(0); M.sd[:]=f.std(0).clamp(min=1e-3); g=(B_[i]==0).flatten(); M.ys[:]=torch.cat((Y[i].float(),O[i].float()),2).flatten(0,1)[g].clamp(-1,1).std(0).clamp(min=1e-4)
    def loss(i):
        x,y,o,w=X[i].float(),Y[i].float(),O[i].float(),(B_[i]==0).float(); e,q=M(x); d=(e-y).view(*y.shape[:2],10,14,3); l=((d.square().sum(-1)+1e-6).sqrt().mean((2,3))+.3*((q-o).square().sum(-1)+1e-4).sqrt())*w; return l.sum()/w.sum().clamp(min=1)
    def ev(i):
        M.eval(); t=torch.zeros(4,device=D)
        with torch.no_grad():
            for j in i.split(256): j=j.to(D); x,y,o,w=X[j].float(),Y[j].float(),O[j].float(),(B_[j]==0).float(); e,q=M(x); t+=torch.stack([(v.square().sum(-1)*w/(y.square().sum(-1)+1e-3 if k<2 else o.square().sum(-1)+1e-3)).sum()/w.sum() for k,v in enumerate((e-y,y,q-o,o))])
        M.train(); return float(1-t[0]/t[1]),float(1-t[2]/t[3])
    op=torch.optim.AdamW(M.parameters(),lr=1e-3,weight_decay=.05); sch=torch.optim.lr_scheduler.OneCycleLR(op,6e-4,total_steps=steps,pct_start=.05); t0=time.time(); best=(-9,None)
    for k in range(steps):
        l=loss(tr[torch.randint(len(tr),(96,))].to(D)); op.zero_grad(); l.backward(); nn.utils.clip_grad_norm_(M.parameters(),1.); op.step(); sch.step()
        if k%1000==999:
            v=ev(va)
            if sum(v)>best[0]: best=(sum(v),{a:b.clone() for a,b in M.state_dict().items()},k+1)
            if k%5000==4999: print(k+1,f'loss {float(l):.4f} explained (error, offset): validation {v[0]:.3f} {v[1]:.3f}',f's {time.time()-t0:.0f}',flush=True)
    M.load_state_dict(best[1]); print('chosen step',best[2],'held out',[round(x,3) for x in ev(te)]); torch.save(dict(net=M.state_dict(),cfg=M.cfg),out); print('JOB_OK')
