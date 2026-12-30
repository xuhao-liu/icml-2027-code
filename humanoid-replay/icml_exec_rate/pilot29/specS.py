"""test S, intervention on the proposal spectrum. in every window the search is confined to the k leading directions of the learned response; the target (cost of the damped step), the directions and the proposal spread are the same for all arms, only the split of the variance over the directions changes: variance ~ lambda^tau, normalised to the same total.
forecast curves (learned response, one unedited trajectory, noise model mm) are written to disk before any edited rollout.
usage: specS.py first m Tclip T out      env TRK=h, CH channel, SRC motions, NB rollouts per window and batch"""
import os,sys; P_='/data/private/user8/opensource/icml_exec_rate/'; sys.path[:0]=[P_+'pilot22',P_+'pilot20']; ARG=sys.argv; sys.argv=['x','r','n','o']; cwd=os.getcwd(); os.chdir(P_+'pilot22')
from chan3 import Chan,stats,gid,OH; from riv import order; from rn import RN; from rj import *; from gd import context
sys.argv=ARG; first,m,TC,T=map(int,sys.argv[1:5]); out=cwd+'/'+sys.argv[5]; HG=os.environ.get('TRK')=='h'
if HG: sys.path.insert(0,P_+'pilot11'); from hg import HTTC,ema; TTC=HTTC

def other(f,first,m,T,seed=11):
    """clips of another file: long enough, torso pitch below 60 degrees, at most one third per category if categories exist; fixed shuffle"""
    z=np.load(L+f); n=z['n']; s0=np.cumsum(n)-n; q=z['q']; O=[i for i in np.flatnonzero(n>=T+5) if np.abs(2*(q[s0[i]:s0[i]+T,3]*q[s0[i]:s0[i]+T,5]-q[s0[i]:s0[i]+T,4]*q[s0[i]:s0[i]+T,6])).max()<np.sin(np.pi/3)]; O=np.array(O); np.random.default_rng(seed).shuffle(O); print(f,'clips long enough',len(O),{c:int((z['cat'][O]==c).sum()) for c in np.unique(z['cat'])} if 'cat' in z.files else '',flush=True); O=O[first:first+m]; print('used',O.tolist(),flush=True); return torch.tensor(np.stack([q[s0[i]:s0[i]+T] for i in O]).astype('f')).to(D)
Q_=other(os.environ['SRC'],first,m,TC) if os.environ.get('SRC') else fresh(first,m,TC); Q_=(ema(Q_) if HG else Q_)[:,:T]; m=len(Q_); W=len(range(0,T-1,20)); Z=torch.load(os.environ['CH'],weights_only=False); C=Z['C']; PHI=Z['phi']; net=RN(C,Z['resp']['r']).to(D); net.load_state_dict(Z['resp']['net']); net.eval()
k_=Chan(C,False).to(D); k_.load_state_dict(Z['model']['k']); k_.eval(); Cg,Cw=Z['model']['Cg'].to(D),Z['model']['Cw'].to(D)
KS=[int(v) for v in os.environ.get('KS','1,2,4,8,16,32').split(',')]; FS=[float(v) for v in os.environ.get('FS','1,2').split(',')]; LS=[1e-4,3e-4,1e-3]; RN_=[2,4,8,16,32,64,128]; RH=[.01,.1,1.,10.]; NB=int(os.environ.get('NB','256')); o1,oN=TTC(W),TTC(W*NB); t0=time.time()
@torch.no_grad()
def fore(cx,A,e0,R,gm,n_=1024,reps=4,xs=None,Ns=None):
    """channel forecast for proposals x = randn @ R (R [W,k,140]); xs: fixed edits [W,n,140] -> expected cost of each"""
    s2,rh,ga=k_(cx,stats(A,e0,Cw)); a=(k_.la-k_.la.mean()).exp()[gid].sqrt(); cn=k_.lc.exp(); Aq=A*ga.sqrt()[:,None,None]*a[None,:,None]; P=(R.square().sum(1)@OH) if xs is None else (xs.square().mean(1)@OH); xe=(P@cn).clamp(min=1e-12); s=s2/(1+xe/k_.lk.exp()); Cv=torch.einsum('wg,gab->wab',P*cn/xe[:,None],Cg); l,V=torch.linalg.eigh(Cv); Lw=(V*l.clamp(min=0).sqrt()[:,None]).transpose(1,2); r_=1-rh*xe/(35+xe); fc=[]
    if xs is not None: ne=(xs.square()@OH)@cn; mu=(e0*r_[:,None])[:,None]+xs@Aq; return torch.stack((mu.square().sum(2),ne*s[:,None]*Cv.diagonal(dim1=1,dim2=2).sum(1)[:,None]),2)
    for _ in range(reps):
        mu=e0*r_[:,None]+(torch.randn(W,1,420,device=D,generator=gm)@Lw)[:,0]*(s*PHI*xe).sqrt()[:,None]; x=torch.randn(W,n_,R.shape[1],device=D,generator=gm)@R; ne=((x.square()@OH)@cn)[:,:,None].sqrt(); y=(mu[:,None]+x@Aq+(torch.randn(W,n_,420,device=D,generator=gm)@Lw)*ne*(s*(1-PHI)).sqrt()[:,None,None]).square().sum(2); fc.append(order(y,Ns))
    return torch.stack(fc).mean(0)
def rate(mu,S,d):
    """C=|y|^2, y ~ N(mu,S) per row, targets d [n,F] -> rate R(d) in bits and the refined bits -log2 P(C<=d) (Bahadur-Rao), 0 where d >= mean"""
    l,V=torch.linalg.eigh(S.double()); l=l.clamp(min=0); b=(V.transpose(1,2)@mu.double()[:,:,None])[:,:,0].square(); out=[]
    for j in range(d.shape[1]):
        t=d[:,j].double(); f=lambda q:(l/(1+2*q*l)+b/(1+2*q*l).square()).sum(1); lo=torch.full((len(mu),1),-15.,device=D,dtype=torch.double); hi=torch.full_like(lo,20.)
        for _ in range(60): md=(lo+hi)/2; hit=f(md.exp())[:,None]>t[:,None]; lo,hi=torch.where(hit,md,lo),torch.where(hit,hi,md)
        q=lo.exp(); u=1+2*q*l; lm=-.5*u.log().sum(1)-(q[:,0]*(b/u).sum(1)); R=-(q[:,0]*t)-lm; Va=(2*l.square()/u.square()+4*l*b/u**3).sum(1); br=R+torch.log(q[:,0]*(2*np.pi*Va).sqrt()+1); easy=t>=f(torch.zeros_like(q)); out.append(torch.stack((torch.where(easy,torch.zeros_like(R),R.clamp(min=0)),torch.where(easy,torch.zeros_like(R),br.clamp(min=0))),1)/np.log(2))
    return torch.stack(out,1).float()
@torch.no_grad()
def closed(cx,A,e0,R,t,reps=2,gm=None):
    """closed form: -log2 P(one draw of the proposal costs at most t) per window, rate alone and with the finite-budget term; shared noise averaged over reps"""
    s2,rh,ga=k_(cx,stats(A,e0,Cw)); a=(k_.la-k_.la.mean()).exp()[gid].sqrt(); cn=k_.lc.exp(); Aq=A*ga.sqrt()[:,None,None]*a[None,:,None]; P=R.square().sum(1)@OH; xe=(P@cn).clamp(min=1e-12); s=s2/(1+xe/k_.lk.exp()); Cv=torch.einsum('wg,gab->wab',P*cn/xe[:,None],Cg); l,V=torch.linalg.eigh(Cv); Lw=(V*l.clamp(min=0).sqrt()[:,None]).transpose(1,2); r_=1-rh*xe/(35+xe); B=R@Aq; S=B.transpose(1,2)@B+Cv*(xe*s*(1-PHI))[:,None,None]; o=[]
    for _ in range(reps): o.append(2.**(-rate(e0*r_[:,None]+(torch.randn(len(cx),1,420,device=D,generator=gm)@Lw)[:,0]*(s*PHI*xe).sqrt()[:,None],S,t)))
    return -torch.log2(torch.stack(o).mean(0).clamp(min=1e-12))
def noise(A,e0,cx,mm):
    s2,rh,ga=k_(cx,stats(A,e0,Cw)); a=(k_.la-k_.la.mean()).exp()[gid].sqrt(); cn=k_.lc.exp(); Aq=A*ga.sqrt()[:,None,None]*a[None,:,None]; bet=cn[gid].sum()/Aq.square().sum((1,2)) # same power for isotropic edits
    return s2,rh,Aq,cn,bet
RC={}
def root_(R,cn):
    if id(R) not in RC: P=R.square().sum(1)@OH; Cv=torch.einsum('wg,gab->wab',P*cn/(P@cn)[:,None],Cg); l,V=torch.linalg.eigh(Cv); RC[id(R)]=(V*l.clamp(min=0).sqrt()[:,None]).transpose(1,2)
    return RC[id(R)]
@torch.no_grad()
def fore2(cx,A,e0,R,gm,mm,ps,Ns,n_=1024,reps=4):
    s2,rh,Aq,cn,bet=noise(A,e0,cx,mm); K_=R.shape[1]; pi=(1-mm)*(R.square()@cn[gid])+mm*bet[:,None]*(R@Aq).square().sum(2); xe=pi.sum(1).clamp(min=1e-12); Lw=root_(R,cn); s=s2/(1+xe/k_.lk.exp()); r_=1-rh*xe/(35+xe); fc=[]; B=R@Aq
    for _ in range(reps):
        mu=e0*r_[:,None]+(torch.randn(W,1,420,device=D,generator=gm)@Lw)[:,0]*(s*PHI*xe).sqrt()[:,None]; Dl=(torch.randn(W,K_,420,device=D,generator=gm)@Lw)*(pi*(s*(1-PHI)*ps)[:,None]).sqrt()[:,:,None]; z=torch.randn(W,n_,K_,device=D,generator=gm); ne=(z.square()@pi[:,:,None]).sqrt() if mm==0 else ((1-mm)*(((z@R).square()@cn[gid])[:,:,None])+mm*bet[:,None,None]*(z@B).square().sum(2,keepdim=True)).sqrt(); y=(mu[:,None]+z@(B+Dl)+(torch.randn(W,n_,420,device=D,generator=gm)@Lw)*ne*(s*(1-PHI)*(1-ps)).sqrt()[:,None,None]).square().sum(2); fc.append(order(y,Ns))
    return torch.stack(fc).mean(0)
@torch.no_grad()
def step2(cx,A,e0,xs,mm):
    s2,rh,Aq,cn,bet=noise(A,e0,cx,mm); y=xs@Aq; xe=(1-mm)*(xs.square()@cn[gid])+mm*bet[:,None]*y.square().sum(2); s=s2[:,None]/(1+xe/k_.lk.exp()); r_=1-rh[:,None]*xe/(35+xe); return ((e0[:,None]*r_[:,:,None])+y).square().sum(2)+s*xe

LAM=3e-4; KS_=[int(v) for v in os.environ.get('K0','4,8').split(',')]; TAU=[-1.,-.5,0.,.5,1.]; NM=4096; MMx,PSx=.3,0.; Ns=[2**j for j in range(13)]
for ci in range(m):
    if os.path.exists(f'{out}_{ci:02d}.pt'): continue
    torch.manual_seed(ci); Q=Q_[ci:ci+1]; w1=Win(o1,Q,1); ar=torch.arange(W,device=D); U=torch.zeros(1,w1.G,35,device=D); z1=torch.zeros(W,1,w1.k,35,device=D); w1.settle(U,11); S0=w1.S; _,E=runx(w1,U,z1); e0=E[:,0]*WV.sqrt(); J0=e0.square().sum(1); g_=torch.Generator(device=D).manual_seed(500+ci); gm=torch.Generator(device=D).manual_seed(900+ci)
    with torch.no_grad(): cx=context(o1,w1,U,S0); A=net(cx)/30
    l,V=torch.linalg.eigh(A@A.transpose(1,2)); l=l.flip(1); V=V.flip(2); g=(V.transpose(1,2)@(A@e0[:,:,None]))[:,:,0]; w=Win(oN,Q,NB); RC.clear(); RR={}; X=[]; FO={}; FS_=[]
    for k in KS_:
        x=-(V[:,:,:k]@(g[:,:k]/(l[:,:k]+LAM))[:,:,None])[:,:,0]; X.append(x); FS_.append(step2(cx,A,e0,x[:,None],MMx)[:,0].cpu())
        for t in TAU: v=(l[:,:k]/l[:,:k].mean(1,keepdim=True))**t; v=(v/v.mean(1,keepdim=True)).sqrt()*(x.norm(dim=1)/k**.5*(1-2**(-16/k))**.5)[:,None]; RR[(k,t)]=V[:,:,:k].transpose(1,2)*v[:,:,None]; FO[(k,t)]=fore2(cx,A,e0,RR[(k,t)],gm,MMx,PSx,Ns,n_=NM).cpu()
    rec=dict(KS=KS_,TAU=TAU,fore=FO,fstep=torch.stack(FS_,1),J0=J0.cpu(),l=l[:,:16].cpu(),time=time.time()); torch.save(rec,f'{out}_{ci:02d}_forecast.pt')
    def simu(x):
        n=x.shape[1]; x=torch.cat((x,x[:,:1].expand(-1,NB-n,-1)),1); z=torch.cat((torch.zeros(W,NB,35,device=D),x),2).view(W,NB,w1.k,35); w.S=sub(S0,ar.repeat_interleave(NB)); _,E=runx(w,U,rotxy(z,w1.h,True)*SC_); return (E*WV.sqrt()).square().sum(2)[:,:n]
    mst=simu(torch.stack(X,1)); pr=torch.cat([torch.cat((V[:,:,:12].transpose(1,2),-V[:,:,:12].transpose(1,2)),1)*X[-1].norm(dim=1)[:,None,None]],1); sc=simu(pr); r_=X[-1].norm(dim=1)[:,None]; gh=(sc[:,:12]-sc[:,12:])/(4*r_); dif=simu(torch.stack([-(V[:,:,:k]@(gh[:,:k]/(l[:,:k]+LAM))[:,:,None])[:,:,0] for k in KS_],1)) # score-only rival that knows the response: 2k scores
    ms={q:order(torch.cat([simu(torch.randn(W,NB,q[0],device=D,generator=g_)@r) for _ in range(NM//NB)],1)[:,:NM],Ns).cpu() for q,r in RR.items()}
    rec.update(step=mst.cpu(),diff=dif.cpu(),meas=ms); torch.save(rec,f'{out}_{ci:02d}.pt'); print(ci,f's {time.time()-t0:.0f}',flush=True)
print('JOB_OK')
