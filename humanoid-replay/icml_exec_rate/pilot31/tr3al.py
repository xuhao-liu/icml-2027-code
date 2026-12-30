"""response network for the relative convention of gen2.py: A(c)=A0+W1 diag(g(c)) W2 (+ context-dependent factors), context = reference, state and the error trajectory of the replay itself.
usage: tr2.py out steps dir[,dir]     env R (rank), HD (width), KF (generated factor pairs), NOE=1 (without the error trajectory), SRC2=A,H,L (sources used), FRAC (share of the windows)"""
import sys,os,glob,time,torch,torch.nn as nn,numpy as np
D='cuda:0'
class RN2(nn.Module):
    def __init__(s,C,r=768,h=2048,kf=0,p=.1,noe=0):
        super().__init__(); s.cfg=dict(C=C,r=r,h=h,kf=kf,p=p,noe=noe); s.register_buffer('mu',torch.zeros(C)); s.register_buffer('sd',torch.ones(C)); s.f=nn.Sequential(nn.Linear(C,h),nn.SiLU(),nn.Dropout(p),nn.Linear(h,h),nn.SiLU(),nn.Dropout(p),nn.Linear(h,h),nn.SiLU(),nn.Dropout(p)); s.g=nn.Linear(h,r); s.A0=nn.Parameter(torch.zeros(280,420)); s.W1=nn.Parameter(torch.randn(280,r)/280**.5); s.W2=nn.Parameter(torch.randn(r,420)*.02/r**.5); nn.init.zeros_(s.g.weight); nn.init.ones_(s.g.bias); s.kf=kf
        if kf: s.u=nn.Linear(h,kf*280); s.v=nn.Linear(h,kf*420); nn.init.normal_(s.u.weight,std=.02/h**.5); nn.init.normal_(s.u.bias,std=1/280**.5); nn.init.zeros_(s.v.weight); nn.init.zeros_(s.v.bias)
    def trunk(s,c): return s.f(((c-s.mu)/s.sd).clamp(-5,5))
    def forward(s,c):
        z=s.trunk(c); A=s.A0+(s.W1[None]*s.g(z)[:,None])@s.W2
        if s.kf: A=A+s.u(z).view(-1,s.kf,280).transpose(1,2)@s.v(z).view(-1,s.kf,420)
        return A
    def pred(s,c,X):
        z=s.trunk(c); y=X@s.A0+((X@s.W1)*s.g(z)[:,None])@s.W2
        if s.kf: y=y+(X@s.u(z).view(-1,s.kf,280).transpose(1,2))@s.v(z).view(-1,s.kf,420)
        return y
def load2(f): z=torch.load(f,map_location=D); M=RN2(**z['cfg']).to(D); M.load_state_dict(z['net']); return M.eval()
if __name__=='__main__':
    out,steps=sys.argv[1],int(sys.argv[2]); ev_=lambda k,d:type(d)(os.environ.get(k,d)); r,h,kf,noe=ev_('RANK',768),ev_('NHID',2048),ev_('KF',0),ev_('NOE',0); fr=ev_('FRAC',1.); nr=ev_('NRUN',16); cut=lambda p:[p[0],p[1],p[2][:,:max(nr,4)].clone() if nr<16 else p[2],p[3][:,:max(nr,4)].clone() if nr<16 else p[3],p[4],p[5]]; P=[cut(torch.load(f)) for d in sys.argv[3].split(',') for f in sorted(glob.glob(d+'/*.pt'))]; cx,e0,f,e,fid,rd=[torch.cat([p[i] for p in P]) for i in range(6)]; del P
    src=fid//10**6; names='AHL'; S=os.environ.get('SRC2','A,H,L').split(','); u=torch.unique(fid); held=u[(u%1000)%20==7]; rm=int(os.environ.get('RMAX','9')); keep_=rd<=rm; te=torch.isin(fid,held); va=torch.isin(fid,u[(u%1000)%20==13]); use=torch.isin(src,torch.tensor([names.index(x) for x in S])); tr=torch.nonzero(~te&~va&use&keep_)[:,0]; print('rounds',torch.bincount(rd.long()).tolist(),'kept',int(keep_.sum()),flush=True); tr=tr[torch.randperm(len(tr),generator=torch.Generator().manual_seed(1))][:round(fr*len(tr))]; va=torch.nonzero(va&use)[:,0]; va=va[torch.randperm(len(va),generator=torch.Generator().manual_seed(3))][:6000]; te=torch.nonzero(te)[:,0]; te=te[torch.randperm(len(te),generator=torch.Generator().manual_seed(2))][:12000]
    WS=torch.load('/data/private/user8/opensource/icml_exec_rate/pilot31/sq.pt').to(D) # square roots of the error weights [10,14,3]
    c=torch.cat((cx.float(),e0.float()*(0 if noe else 1)),1); print('windows',len(c),'train',len(tr),'held out',len(te),{names[i]:int((src[te]==i).sum()) for i in range(3)},'context',c.shape[1],flush=True); torch.manual_seed(0); big=c.element_size()*c.nelement()<12e9; cg=c.to(D) if big else c; i_=tr[torch.randperm(len(tr))[:20000]]; M=RN2(c.shape[1],r,h,kf,p=ev_('DROP',.1),noe=noe).to(D); M.mu[:]=c[i_].mean(0).to(D); M.sd[:]=c[i_].std(0).clamp(min=1e-3).to(D); mk_=os.environ.get('MASK',''); C0_=cx.shape[1]; assert C0_==1036; M.sd[(C0_ if mk_=='e' else 924 if mk_=='ref' else c.shape[1]):]=1e9
    def bat(i,nr=nr): x,y=f[i][:,:nr].to(D).float(),e[i][:,:nr].to(D).float(); return (cg[i.to(D)] if big else c[i].to(D)),x-x.mean(1,keepdim=True),(y-y.mean(1,keepdim=True))
    # start from the best constant matrix
    H=torch.zeros(280,280,device=D); V=torch.zeros(280,420,device=D)
    for i in i_.split(500): _,x,y=bat(i); s=1/(y.square().sum(2).mean(1)+20.); H+=torch.einsum('n,nka,nkb->ab',s,x,x); V+=torch.einsum('n,nka,nkb->ab',s,x,y)
    M.A0.data=torch.linalg.solve(H+3e-3*H.diagonal().mean()*torch.eye(280,device=D),V)
    pel=lambda d:(d.view(*d.shape[:-1],10,14,3)/WS)[...,4,:,:2].mean(-2)
    def ev(F,te=te,num=False):
        T=torch.zeros(3,4,device=D); q=[]
        with torch.no_grad():
            for i in te.split(500):
                C,x,y=bat(i,16); d=y-F(C,x); s_=src[i].to(D); a=torch.stack((d.square().sum((1,2)),y.square().sum((1,2)),pel(d).square().sum((1,2)),pel(y).square().sum((1,2))),1); T.index_add_(0,s_,a); q.append(1-a[:,0]/a[:,1])
        if num: return float(sum(1-T[k,0]/T[k,1] for k in range(3) if T[k,1]>0))
        return 'explained all/pelvis '+' '.join(f'{names[k]} {float(1-T[k,0]/T[k,1]):.3f}/{float(1-T[k,2]/T[k,3]):.3f}' for k in range(3) if T[k,1]>0)+f' median window {float(torch.cat(q).median()):.3f}'
    print('constant:',ev(lambda C,x:x@M.A0),flush=True); o=torch.optim.AdamW(M.parameters(),lr=1e-3,weight_decay=.05); BS=ev_('BS',256); sch=torch.optim.lr_scheduler.OneCycleLR(o,ev_('LR',1.5e-3),total_steps=steps,pct_start=.05); t0=time.time(); run=0.; best=(-9,None)
    for k in range(steps):
        i=tr[torch.randint(len(tr),(BS,))]; C,x,y=bat(i); w=1/(y.square().sum(2).mean(1)+20.); d=y-M.pred(C,x); l=(d.square().sum(2).mean(1)*w).sum()/(y.square().sum(2).mean(1)*w).sum(); o.zero_grad(); l.backward(); nn.utils.clip_grad_norm_(M.parameters(),1.); o.step(); sch.step(); run=.99*run+.01*float(l) if k else float(l)
        if k%500==499:
            M.eval(); q_=ev(M.pred,va,True); M.train()
            if q_>best[0]: best=(q_,{a:b.clone() for a,b in M.state_dict().items()},k+1)
        if k%2000==1999 or k==steps-1: M.eval(); print(k+1,f'train {1-run:.3f}',ev(M.pred),f's {time.time()-t0:.0f}',flush=True); M.train()
    M.load_state_dict(best[1]); M.eval(); print('checkpoint chosen on the validation files: step',best[2],ev(M.pred)); torch.save(dict(net=M.state_dict(),cfg=M.cfg),out); print('JOB_OK')
