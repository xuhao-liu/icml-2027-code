"""frozen forecast test (PROTOCOL.md). All forecasts of a clip are computed and written to disk BEFORE its first edited rollout.
usage: fz3.py first m Tclip T out draws       env: TRK=h second tracker; CH channel file (chan3.py); DES=1 design shapes; ONLY=1 no rollouts"""
import os,sys,glob; P_='/data/private/user8/opensource/icml_exec_rate/'; sys.path[:0]=[P_+'pilot22',P_+'pilot20']; os.chdir(P_+'pilot22'); ARG=sys.argv; sys.argv=['x','r','n','o']
from chan3 import Chan,Riv,stats,gid,OH,ng; from riv import order; from rn import RN; from rj import *; from gd import context
sys.argv=ARG
first,m,TC,T=map(int,sys.argv[1:5]); out=sys.argv[5]; K=int(sys.argv[6]); HG=os.environ.get('TRK')=='h'; ONLY=bool(os.environ.get('ONLY')); DES=bool(os.environ.get('DES'))
if HG: sys.path.insert(0,P_+'pilot11'); from hg import HTTC,ema; TTC=HTTC
Q_=fresh(first,m,TC); Q_=(ema(Q_) if HG else Q_)[:,:T]; m=len(Q_); W=len(range(0,T-1,20)); Z=torch.load(os.environ['CH'],weights_only=False); C=Z['C']; PHI=Z['phi']; net=RN(C,Z['resp']['r']).to(D); net.load_state_dict(Z['resp']['net']); net.eval(); Af=Z['Af'].to(D); KN2={}
for nm in ('model','free'): k_=Chan(C,nm=='free').to(D); k_.load_state_dict(Z[nm]['k']); k_.eval(); KN2[nm]=(k_,Z[nm]['Cg'].to(D),Z[nm]['Cw'].to(D))
R2,R3=Riv(C,2).to(D),Riv(C,3).to(D); R2.load_state_dict(Z['two']); R3.load_state_dict(Z['curve']); R2.eval(); R3.eval()
I=torch.eye(140,device=D); dg=lambda a,kn:torch.diag(torch.cat([a*s for s in kn])); v=lambda i,j:torch.zeros(35,device=D).index_fill(0,torch.arange(i,j,device=D),1.)
def matched():
    xs=[]
    for f_ in sorted(glob.glob(('rdh' if HG else '../pilot20/rd')+'/*.pt')):
        z_=torch.load(f_); ok=((z_[3]//100)%20==7)&(z_[3]%100==0)
        for c,e in zip(z_[0][ok].split(256),(z_[2][ok][:,0].float()/30).split(256)):
            with torch.no_grad(): A=net(c.to(D))/30
            e=e.to(D); xs.append(-torch.linalg.solve(A@A.transpose(1,2)+1e-3*I,A@e[:,:,None])[:,:,0]/e.norm(dim=1,keepdim=True).clamp(min=1e-3))
    xs=torch.cat(xs); l,V=torch.linalg.eigh(xs.T@xs/len(xs)); return (V*l.clamp(min=0).sqrt()).T
def shapes():
    """proposals x = r Rt (times the window's rms error if the flag is 1). final: 'legs' and 'constant' were never used in design"""
    con=torch.zeros(140,140,device=D)
    for k in range(4): con[:35,k*35:k*35+35]=torch.eye(35,device=D)
    o={'usual':(I,0),'half':(.5*I,0),'matched':(torch.load(('mh' if HG else 'mm')+'.pt').to(D),1)}
    if DES: o.update({'arms':(1.5*dg(v(18,35),[1,1,1,1]),0),'first':(dg(v(0,35),[2,0,0,0]),0)})
    else: o.update({'legs':(1.5*dg(v(6,18),[1,1,1,1]),0),'constant':(con,0)})
    return o
mf=('mh' if HG else 'mm')+'.pt'
if not os.path.exists(mf): torch.save(matched().cpu(),mf)
PR=shapes(); Ns=[2**k for k in range(int(np.log2(K))+1)]; NB=1 if ONLY else min(128,max(1,6000//W)); o1,oN=TTC(W),TTC(W*NB); t0=time.time(); FR=[.9,.75,.6,.45,.3]; LS=[1e-4,3e-4,1e-3]
def rate(mu,S,d):
    """C=|y|^2, y ~ N(mu,S) per row, targets d [n,F] -> rate R(d) in bits and the refined bits -log2 P(C<=d) (Bahadur-Rao), 0 where d >= mean"""
    l,V=torch.linalg.eigh(S.double()); l=l.clamp(min=0); b=(V.transpose(1,2)@mu.double()[:,:,None])[:,:,0].square(); out=[]
    for j in range(d.shape[1]):
        t=d[:,j].double(); f=lambda q:(l/(1+2*q*l)+b/(1+2*q*l).square()).sum(1); lo=torch.full((len(mu),1),-15.,device=D,dtype=torch.double); hi=torch.full_like(lo,20.)
        for _ in range(60): md=(lo+hi)/2; hit=f(md.exp())[:,None]>t[:,None]; lo,hi=torch.where(hit,md,lo),torch.where(hit,hi,md)
        q=lo.exp(); u=1+2*q*l; lm=-.5*u.log().sum(1)-(q[:,0]*(b/u).sum(1)); R=-(q[:,0]*t)-lm; Va=(2*l.square()/u.square()+4*l*b/u**3).sum(1); br=R+torch.log(q[:,0]*(2*np.pi*Va).sqrt()+1); easy=t>=f(torch.zeros_like(q)); out.append(torch.stack((torch.where(easy,torch.zeros_like(R),R.clamp(min=0)),torch.where(easy,torch.zeros_like(R),br.clamp(min=0))),1)/np.log(2))
    return torch.stack(out,1).float()
@torch.no_grad()
def forecast(nm,cx,A,e0,Rt,sw,d,gm,reps=8,bits=True):
    k_,Cg,Cw=KN2[nm]; J0=e0.square().sum(1); s2,rh,ga=k_(cx,stats(A,e0,Cw)); a=(k_.la-k_.la.mean()).exp()[gid].sqrt(); cn=k_.lc.exp(); P=sw.square()[:,None]*(Rt.square().sum(0)@OH)[None]; xe=P@cn; s=s2/(1+xe/k_.lk.exp()); Cv=torch.einsum('wg,gab->wab',P*cn/xe[:,None],Cg); l,V=torch.linalg.eigh(Cv); Lw=(V*l.clamp(min=0).sqrt()[:,None]).transpose(1,2); r_=1-rh*xe/(35+xe); fc=[];bt=[]; W=len(cx); Aq=A*ga.sqrt()[:,None,None]*a[None,:,None]; B=(Rt@Aq)*sw[:,None,None]; S=B.transpose(1,2)@B+Cv*(xe*s*(1-PHI))[:,None,None]; n_=max(K,1024)
    for _ in range(reps):
        mu=e0*r_[:,None]+(torch.randn(W,1,420,device=D,generator=gm)@Lw)[:,0]*(s*PHI*xe).sqrt()[:,None]; x=(torch.randn(W,n_,140,device=D,generator=gm)@Rt)*sw[:,None,None]; ne=((x.square()@OH)@cn)[:,:,None].sqrt(); y=(mu[:,None]+x@Aq+(torch.randn(W,n_,420,device=D,generator=gm)@Lw)*ne*(s*(1-PHI)).sqrt()[:,None,None]).square().sum(2); fc.append(order(y,Ns)); q=((y[:,:,None]<=d[:,None]).float().mean(1))[:,:,None]; bt.append(torch.cat((2.**(-rate(mu,S,d)),q),2) if bits else q)
    bt=torch.stack(bt).mean(0); return torch.stack(fc).mean(0),bt,P
for ci in range(m):
    torch.manual_seed(ci); Q=Q_[ci:ci+1]; w1=Win(o1,Q,1); ar=torch.arange(W,device=D); U=torch.zeros(1,w1.G,35,device=D); z1=torch.zeros(W,1,w1.k,35,device=D); w1.settle(U,11); S0=w1.S; _,E=runx(w1,U,z1); e0=E[:,0]*WV.sqrt(); J0=e0.square().sum(1); g_=torch.Generator(device=D).manual_seed(500+ci); gm=torch.Generator(device=D).manual_seed(900+ci); F={}
    with torch.no_grad():
        cx=context(o1,w1,U,S0); A=net(cx)/30; d=J0[:,None]*torch.tensor(FR,device=D); nn_=torch.log2(torch.tensor(Ns,dtype=torch.float,device=D))
        for nm,(Rt,sc) in PR.items():
            sw=J0.sqrt() if sc else torch.ones(W,device=D); f1,b1,P=forecast('model',cx,A,e0,Rt,sw,d,gm); f4,b4,_=forecast('free',cx,Af[None].expand(W,-1,-1),e0,Rt,sw,d,gm,bits=False)
            p2=R2(cx,J0,P); m_=p2[:,0]+torch.log(J0+1e-5)+Z['bias']; yl=(torch.randn(W,16,1024,device=D,generator=gm)*p2[:,1].exp()[:,None,None]+m_[:,None,None]+Z['tau']*torch.randn(W,16,1,device=D,generator=gm)).exp(); f2=torch.stack([order(yl[:,j],Ns) for j in range(16)]).mean(0); b2=(yl[...,None]<=d[:,None,None]).float().mean((1,2)); p3=R3(cx,J0,P); f3=J0[:,None]*torch.exp(p3[:,:1]+p3[:,1:2]*nn_+p3[:,2:]*nn_*nn_/5)
            F[nm]=dict(model=f1,p_rate=b1[...,0],p_refined=b1[...,1],p_draws=b1[...,2],free=f4,p_free=b4[...,0],two=f2,p_two=b2,curve=f3)
        st=torch.stack([-torch.linalg.solve(A@A.transpose(1,2)+l_*I,A@e0[:,:,None])[:,:,0] for l_ in LS],1)
    cp=lambda q:{k:(v.cpu() if torch.is_tensor(v) else v) for k,v in q.items()}; torch.save(dict(F={k:cp(v) for k,v in F.items()},J0=J0.cpu(),Ns=Ns,FR=FR,x2=st.square().sum(2).cpu(),cx=cx.cpu(),e0=e0.cpu()),f'{out}_{ci:02d}_forecast.pt')
    if ONLY: print(ci,f's {time.time()-t0:.0f}',flush=True); continue
    torch.cuda.empty_cache(); w=Win(oN,Q,NB)
    def simu(x):
        n=x.shape[1]; x=torch.cat((x,x[:,:1].expand(-1,NB-n,-1)),1); z=torch.cat((torch.zeros(W,NB,35,device=D),x),2).view(W,NB,w1.k,35); w.S=sub(S0,ar.repeat_interleave(NB)); _,E=runx(w,U,rotxy(z,w1.h,True)*SC_); return (E*WV.sqrt()).square().sum(2)[:,:n]
    Y={}
    for nm,(Rt,sc) in PR.items(): sw=J0.sqrt() if sc else torch.ones(W,device=D); Y[nm]=torch.cat([simu((torch.randn(W,NB,140,device=D,generator=g_)@Rt)*sw[:,None,None]) for _ in range((K+NB-1)//NB)],1)[:,:K].cpu()
    torch.save(dict(Y=Y,step=simu(st).cpu()),f'{out}_{ci:02d}_measured.pt'); print(ci,f's {time.time()-t0:.0f}',flush=True)
print('JOB_OK')
