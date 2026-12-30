"""channel with one noise covariance and one response gain per edit group (12 = root/legs/upper body x 4 knots), fitted to mean and variance of the cost of offline draws (iid and structured spreads).
e(x) = (1-rho) e0 + sum_g sqrt(gam a_g) x_g A_g(c) + noise,   noise power s2(c) xe/(1+xe/kap), xe = sum_g c_g |x_g|^2, covariance sum_g c_g |x_g|^2 C_g / xe, share phi common to all draws of a window
usage: chan3.py out phi_file dir dir ...    also fits the rivals on the same windows: 'free' (same channel, no context), 'two' (lognormal moments) and 'curve', both told the 12 group powers"""
import os,sys,glob,time; sys.path[:0]=['/data/private/user8/opensource/icml_exec_rate/pilot22','/data/private/user8/opensource/icml_exec_rate/pilot20']; import torch,torch.nn as nn,numpy as np
A_=sys.argv; sys.argv=['x','r','n','o']; from rn import RN; from riv import order; sys.argv=A_
D='cuda:0'; part=torch.zeros(35,dtype=torch.long); part[6:18]=1; part[18:]=2; gid=(torch.arange(4)[:,None]*3+part[None]).flatten().to(D); OH=torch.nn.functional.one_hot(gid,12).float(); ng=OH.sum(0)
def net_(I,O,h,p,zero=False):
    f=nn.Sequential(nn.Linear(I,h),nn.SiLU(),nn.Dropout(p),nn.Linear(h,h),nn.SiLU(),nn.Dropout(p),nn.Linear(h,O))
    if zero: nn.init.zeros_(f[-1].weight); nn.init.zeros_(f[-1].bias)
    return f
class Chan(nn.Module):
    """st [w,6]: iid statistics of the window (see stats)"""
    def __init__(s,C,free=False): super().__init__(); s.free=free; s.register_buffer('mu',torch.zeros(C+6)); s.register_buffer('sd',torch.ones(C+6)); s.f=net_(C+6,3,384,.25,True); s.la=nn.Parameter(torch.zeros(12)); s.lc=nn.Parameter(torch.zeros(12)); s.lk=nn.Parameter(torch.tensor(7.5)); s.b=nn.Parameter(torch.tensor([-10.3,0.,0.]))
    def forward(s,c,st):
        z=s.b.expand(len(c),3) if s.free else s.b+s.f(((torch.cat((c,torch.log(st+1e-9)),1)-s.mu)/s.sd).clamp(-5,5)); return z[:,0].exp(),.3*torch.tanh(z[:,1]*.5+.2),z[:,2].exp() # s2, rho, gam
def stats(A,e0,Cw): G=A@A.transpose(1,2); Ae=(A@e0[:,:,None])[:,:,0]; return torch.stack((e0.square().sum(1),G.diagonal(dim1=1,dim2=2).sum(1)/140,G.square().sum((1,2))/140**2,((A@Cw)*A).sum((1,2))/140,Ae.square().sum(1)/140,((e0@Cw)*e0).sum(1)),1)
def gstats(A,e0,P,Cg):
    """per window with group powers P [w,12]: t [w,12], T2 [w,12,12], X [w,12,12] (signal group, noise group), q1 [w,12], q2 [w,12]"""
    p=P/ng; G=A@A.transpose(1,2); t=(G.diagonal(dim1=1,dim2=2)@OH)*p; T2=torch.einsum('wab,ag,bh->wgh',G.square(),OH,OH)*p[:,:,None]*p[:,None]; X=torch.stack([(((A@C)*A).sum(2)@OH)*p*P[:,h:h+1] for h,C in enumerate(Cg)],2); q1=((A@e0[:,:,None])[:,:,0].square()@OH)*p; q2=torch.stack([((e0@C)*e0).sum(1) for C in Cg],1)*P; return t,T2,X,q1,q2
def moments(o,J,P,gs,CC,phi):
    """o = (s2,rho,gam,a,c,kap)"""
    s2,rh,ga,a,c,k=o; t,T2,X,q1,q2=gs; ag=ga[:,None]*a; xe=P@c; r=1-rh*xe/(35+xe); s=s2/(1+xe/k); cP=c*P; C2=((cP@CC)*cP).sum(1); S=t.mul(ag).sum(1); XX=torch.einsum('wgh,wg,h->w',X,ag,c); TT=torch.einsum('wgh,wg,wh->w',T2,ag,ag); si=s*(1-phi); m=J*r*r+S+s*xe; v=2*(TT+2*si*XX+si*si*C2)+4*r*r*((ag*q1).sum(1)+si*(q2@c))+4*s*phi*(XX+si*C2); return m,v
class Riv(nn.Module):
    def __init__(s,C,O): super().__init__(); s.register_buffer('mu',torch.zeros(C+13)); s.register_buffer('sd',torch.ones(C+13)); s.f=net_(C+13,O,512,.2)
    def forward(s,c,J,P): return s.f(((s.inp(c,J,P)-s.mu)/s.sd).clamp(-5,5))
    def inp(s,c,J,P): return torch.cat((c,torch.log(J+1e-5)[:,None],torch.log(P+1e-2)),1)
Ns=[1,2,4,8,16,32]
if __name__=='__main__':
    out,phf=sys.argv[1:3]; dirs=sys.argv[3:]; PP=[(torch.load(f),i) for i,d in enumerate(dirs) for f in sorted(glob.glob(d+'/*.pt'))]; c,X,E,g=[torch.cat([p[i] for p,_ in PP]) for i in range(4)]; src=torch.cat([torch.full((len(p[0]),),i) for p,i in PP]); del PP; seg=g//100; te=seg%20==7; cg=c.to(D); C=c.shape[1]; half=(seg//20+seg)%2; t0=time.time(); phi=float(torch.load(phf)['phi']); print('windows',len(c),'per source',torch.bincount(src).tolist(),flush=True)
    raw=lambda i:(X[i].to(D).float()[:,1:],E[i].to(D).float()/30)
    def bat(i): x,e=X[i].to(D).float(),E[i].to(D).float(); s=x[:,1:].std((1,2)); x=x-x.mean(1,keepdim=True); e=e-e.mean(1,keepdim=True); return cg[i.to(D)],x/s[:,None,None],e/s[:,None,None]
    H=0;R=0
    for i in torch.nonzero(~te)[:,0].split(512): x,e=raw(i); d=e[:,1:]-e[:,:1]; w=1/x.square().sum(2).mean(1)[:,None,None]; H=H+torch.einsum('wna,wnb->ab',(x*w).double(),x.double()); R=R+torch.einsum('wna,wnb->ab',(x*w).double(),d.double())
    Af=torch.linalg.solve(H+1e-3*H.diagonal().mean()*torch.eye(140,device=D),R).float()
    def fit(tr,steps,r=768):
        M=RN(C,r).to(D); M.mu[:]=cg[tr.to(D)].mean(0); M.sd[:]=cg[tr.to(D)].std(0).clamp(min=1e-3); M.A0.data=Af*30; o=torch.optim.AdamW(M.parameters(),lr=1e-3,weight_decay=.05); sch=torch.optim.lr_scheduler.OneCycleLR(o,2e-3,total_steps=steps,pct_start=.05)
        for k in range(steps): i=tr[torch.randint(len(tr),(256,))]; cc,x,e=bat(i); l=(e-M.pred(cc,x)).square().sum()/e.square().sum(); o.zero_grad(); l.backward(); nn.utils.clip_grad_norm_(M.parameters(),1.); o.step(); sch.step()
        return M.eval()
    @torch.no_grad()
    def share(M,ix):
        a=b=0
        for i in ix.split(256): cc,x,e=bat(i); a+=float((e-M.pred(cc,x)).square().sum()); b+=float(e.square().sum())
        return 1-a/b
    tr=torch.nonzero(~te)[:,0]; T=torch.nonzero(te)[:,0]; I0,I1=[torch.nonzero((half==h)&~te)[:,0] for h in (0,1)]; ov=lambda i:torch.cat([i]+[i[src[i]==j].repeat(max(0,min(5,int((src[i]==0).sum()//max(1,(src[i]==j).sum()))-1))) for j in range(1,len(dirs))]); print('training draws per source after repeats',torch.bincount(src[ov(tr)]).tolist()); Ma=fit(ov(tr),14000); M0=fit(ov(I0),9000); M1=fit(ov(I1),9000); print('explained share held out, by source',[round(share(Ma,T[src[T]==j]),3) for j in range(len(dirs))],'s',round(time.time()-t0),flush=True)
    free=lambda c:(Af*30)[None].expand(len(c),-1,-1)
    @torch.no_grad()
    def gcov(M,ix,s2f):
        F=0;R=0
        for i in ix.split(256):
            x,e=raw(i); cc=cg[i.to(D)]; A=M(cc)/30; q=e[:,1:]-e[:,:1]-x@A; n2=x.square().sum(2); s=s2f(cc,A,e[:,0]); q=(q/(s[:,None,None]*n2[:,:,None]).sqrt()).reshape(-1,420); f=((x.square()@OH)/n2[:,:,None]).reshape(-1,12); F=F+f.double().T@f.double(); R=R+torch.einsum('ng,na,nb->gab',f,q,q).double()
        F=F+1e-3*F.diagonal().mean()*torch.eye(12,device=D); Cg=torch.linalg.solve(F,R.flatten(1)).view(12,420,420); tr0=Cg.diagonal(dim1=1,dim2=2).sum(1); l,V=torch.linalg.eigh(Cg); Cg=(V*l.clamp(min=0)[:,None])@V.transpose(1,2); Cg=Cg/Cg.diagonal(dim1=1,dim2=2).sum(1)[:,None,None]; tr0=tr0.clamp(min=.02*tr0.mean()); return Cg.float(),(tr0/(tr0*ng/140).sum()).float()
    @torch.no_grad()
    def collect(M,ix,Cw,Cg):
        o=[]
        for i in ix.split(256):
            x,e=raw(i); A=M(cg[i.to(D)])/30; P=(x.square()@OH).mean(1); y=e[:,1:].square().sum(2); o.append((stats(A,e[:,0],Cw),P,*gstats(A,e[:,0],P,Cg),y.mean(1),y.var(1)))
        return [torch.cat(v) for v in zip(*o)]
    SV={}
    for nm in ('model','free'):
        fr=nm=='free'; nets=[(Ma,T)] if fr else [(M0,I1),(M1,I0)]; mt=free if fr else Ma; s2f=lambda cc,A,e:torch.full((len(cc),),1e-4,device=D)
        for rnd in range(2):
            Cg,c0=gcov(mt,T,s2f); Cw=torch.einsum('g,gab->ab',c0*ng/140,Cg); CC=torch.einsum('gab,hab->gh',Cg,Cg); tix=torch.cat((ov(I1),ov(I0))); S=[torch.cat(v) for v in zip(collect(free if fr else M0,ov(I1),Cw,Cg),collect(free if fr else M1,ov(I0),Cw,Cg))]; ST=collect(mt,T,Cw,Cg); K=Chan(C,fr).to(D); K.lc.data=torch.log(c0); z=torch.cat((cg[tix.to(D)],torch.log(S[0]+1e-9)),1); K.mu[:]=z.mean(0); K.sd[:]=z.std(0).clamp(min=1e-3); n_=8000 if rnd==0 else 14000; o=torch.optim.AdamW([dict(params=K.f.parameters(),weight_decay=.1),dict(params=[K.la,K.lc,K.lk,K.b],weight_decay=0.,lr=3e-3)],lr=1e-3); sch=torch.optim.lr_scheduler.OneCycleLR(o,[1e-3,5e-3],total_steps=n_,pct_start=.05); tg=tix.to(D)
            def loss(i,S,tg): J=S[0][i,0]; P=S[1][i]; a=(K.la-K.la.mean()).exp(); s2,rh,ga=K(cg[tg[i]],S[0][i]); m,v=moments((s2,rh,ga,a,K.lc.exp(),K.lk.exp()),J,P,[u[i] for u in S[2:7]],CC,phi); a_=torch.log(m)-torch.log(S[7][i]); b_=torch.log(v)-torch.log(S[8][i]); return a_,b_
            for k in range(n_):
                i=torch.randint(len(tg),(512,),device=D); a_,b_=loss(i,S,tg); l=4*a_.square().mean()+.25*b_.square().mean(); o.zero_grad(); l.backward(); o.step(); sch.step()
            K.eval()
            with torch.no_grad():
                a_,b_=[torch.cat(v) for v in zip(*[loss(i,ST,T.to(D)) for i in torch.arange(len(T),device=D).split(1024)])]; print(nm,'round',rnd,'held out by source: log-mean rms/bias, log-variance rms/bias',' | '.join(f'{float(a_[q].square().mean().sqrt()):.3f} {float(a_[q].mean()):.3f} {float(b_[q].square().mean().sqrt()):.3f} {float(b_[q].mean()):.3f}' for q in [(src[T]==j).to(D) for j in range(len(dirs))]),'s',round(time.time()-t0),flush=True)
            def s2f(cc,A,e,K=K,Cw=Cw): return K(cc,stats(A,e,Cw))[0]
        print('  gains of the response, root legs upper by knot',[[round(float(v),2) for v in r] for r in (K.la-K.la.mean()).exp().view(4,3)],'\n  noise per unit',[[round(float(v),2) for v in r] for r in K.lc.exp().view(4,3)],'kap',round(float(K.lk.exp())),flush=True); SV[nm]=dict(k=K.state_dict(),Cg=Cg.cpu(),Cw=Cw.cpu()); SV[nm+'_']=(K,Cg,Cw,ST)
        del S; torch.cuda.empty_cache()
    # rivals told the group powers
    J=[];P=[];Y=[]
    for i in torch.arange(len(c)).split(1024): x,e=raw(i); J.append(e[:,0].square().sum(1)); P.append((x.square()@OH).mean(1)); Y.append(e[:,1:].square().sum(2))
    J,P,Y=torch.cat(J),torch.cat(P),torch.cat(Y); ly=torch.log(Y+1e-6); nn_=torch.log2(torch.tensor(Ns,dtype=torch.float,device=D)); Bn=torch.cat([torch.log(order(y,Ns).float()/j[:,None]) for y,j in zip(Y.split(4096),J.split(4096))]); trd=ov(tr).to(D); Td=T.to(D); RV={}
    for nm,o_ in (('two',2),('curve',3)):
        M=Riv(C,o_).to(D); z=M.inp(cg[trd],J[trd],P[trd]); M.mu[:]=z.mean(0); M.sd[:]=z.std(0).clamp(min=1e-3); op=torch.optim.AdamW(M.parameters(),lr=1e-3,weight_decay=.05); n_=12000; sch=torch.optim.lr_scheduler.OneCycleLR(op,1e-3,total_steps=n_,pct_start=.05)
        def ls(i):
            p=M(cg[i],J[i],P[i])
            return ((p[:,0]+torch.log(J[i]+1e-5)-ly[i].mean(1)).square()+(p[:,1]-torch.log(ly[i].std(1)+1e-3)).square()).mean() if nm=='two' else (p[:,:1]+p[:,1:2]*nn_+p[:,2:]*nn_*nn_/5-Bn[i]).square().mean()
        for k in range(n_): l=ls(trd[torch.randint(len(trd),(512,),device=D)]); op.zero_grad(); l.backward(); op.step(); sch.step()
        M.eval(); RV[nm]=M; SV[nm]=M.state_dict()
        if nm=='two':
            with torch.no_grad(): r=ly[Td].mean(1)-M(cg[Td],J[Td],P[Td])[:,0]-torch.log(J[Td]+1e-5); SV['tau']=float(r.std()); SV['bias']=float(r.mean())
    res={k:[] for k in ('meas','model','free','two','curve')}
    with torch.no_grad():
        for j in torch.arange(len(T)).split(64):
            i=T[j]; jd=j.to(D); x,e=raw(i); cc=cg[i.to(D)]; W=len(i); res['meas'].append(order(e[:,1:].square().sum(2),Ns)); Pj=(x.square()@OH).mean(1); J0=e[:,0].square().sum(1)
            for nm in ('model','free'):
                K,Cg,Cw,ST=SV[nm+'_']; A=(Ma if nm=='model' else free)(cc)/30; s2,rh,ga=K(cc,stats(A,e[:,0],Cw)); a=(K.la-K.la.mean()).exp()[gid]; cn=K.lc.exp(); xe=Pj@cn; s=s2/(1+xe/K.lk.exp()); Lc,Vc=torch.linalg.eigh(torch.einsum('wg,gab->wab',Pj*cn/xe[:,None],Cg)); Lw=(Vc*Lc.clamp(min=0).sqrt()[:,None]).transpose(1,2); y=[]
                for r in range(8): u=torch.randn(W,256,140,device=D)*(Pj/ng)[:,gid].sqrt()[:,None]; ne=((u.square()@OH)@cn)[:,:,None].sqrt(); mu=e[:,0]*(1-rh*xe/(35+xe))[:,None]+(torch.randn(W,1,420,device=D)@Lw)[:,0]*(s*phi*xe).sqrt()[:,None]; y.append(order((mu[:,None]+(u*a.sqrt())@A*ga.sqrt()[:,None,None]+(torch.randn(W,256,420,device=D)@Lw)*ne*(s*(1-phi)).sqrt()[:,None,None]).square().sum(2),Ns))
                res[nm].append(torch.stack(y).mean(0))
            p=RV['two'](cc,J0,Pj); m_=p[:,0]+torch.log(J0+1e-5)+SV['bias']; q=(torch.randn(W,16,512,device=D)*p[:,1].exp()[:,None,None]+m_[:,None,None]+SV['tau']*torch.randn(W,16,1,device=D)).exp(); res['two'].append(torch.stack([order(q[:,k],Ns) for k in range(16)]).mean(0)); p=RV['curve'](cc,J0,Pj); res['curve'].append((J0[:,None]*torch.exp(p[:,:1]+p[:,1:2]*nn_+p[:,2:]*nn_*nn_/5)).double())
    R={k:torch.cat(v) for k,v in res.items()}
    for d in range(len(dirs)):
        q=(src[T]==d).to(D); print(dirs[d],'held-out windows',int(q.sum()),'N',Ns)
        for k in ('model','free','two','curve'): print(f'  {k:6s} pooled ratio',' '.join(f'{x:.3f}' for x in (R[k][q].mean(0)/R['meas'][q].mean(0)).tolist()),'| per window mean |log error|',' '.join(f'{x:.3f}' for x in torch.log(R[k][q]/R['meas'][q]).abs().mean(0).tolist()),flush=True)
    for k in ('model_','free_'): SV.pop(k)
    torch.save(dict(SV,resp=dict(net=Ma.state_dict(),C=C,r=768),Af=Af.cpu(),phi=phi,C=C),out); print('JOB_OK s',round(time.time()-t0))
