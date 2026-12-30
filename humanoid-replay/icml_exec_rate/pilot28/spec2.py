"""intervention on the response spectrum: in every window the search and the damped step are confined to k edit directions (eigenvectors of A(c)A(c)', chosen before any edited rollout). len(LV) subspaces per window with the same k, the same proposal spread, the same damping and the same forecast error ratio eta, but different spectra: forecast bits spread evenly over what the window offers.
usage: spec.py first m Tclip T out        env TRK=h, CH channel, SRC motions, CS step mismatch factor, K0 directions, LV levels, NM draws"""
import os,sys; P_='/data/private/user8/opensource/icml_exec_rate/'; sys.path[:0]=[P_+'pilot22',P_+'pilot20']; ARG=sys.argv; sys.argv=['x','r','n','o']; cwd=os.getcwd(); os.chdir(P_+'pilot22')
from chan3 import Chan,stats,gid,OH; from riv import order; from rn import RN; from rj import *; from gd import context
sys.argv=ARG; first,m,TC,T=map(int,sys.argv[1:5]); out=cwd+'/'+sys.argv[5]; HG=os.environ.get('TRK')=='h'
if HG: sys.path.insert(0,P_+'pilot11'); from hg import HTTC,ema; TTC=HTTC

def other(f,first,m,T,seed=11):
    """clips of another file: long enough, torso pitch below 60 degrees, at most one third per category if categories exist; fixed shuffle"""
    z=np.load(L+f); n=z['n']; s0=np.cumsum(n)-n; q=z['q']; O=[i for i in np.flatnonzero(n>=T+5) if np.abs(2*(q[s0[i]:s0[i]+T,3]*q[s0[i]:s0[i]+T,5]-q[s0[i]:s0[i]+T,4]*q[s0[i]:s0[i]+T,6])).max()<np.sin(np.pi/3)]; O=np.array(O); np.random.default_rng(seed).shuffle(O); print(f,'clips long enough',len(O),{c:int((z['cat'][O]==c).sum()) for c in np.unique(z['cat'])} if 'cat' in z.files else '',flush=True); O=O[first:first+m]; print('used',O.tolist(),flush=True); return torch.tensor(np.stack([q[s0[i]:s0[i]+T] for i in O]).astype('f')).to(D)
Q_=other(os.environ['SRC'],first,m,TC) if os.environ.get('SRC') else fresh(first,m,TC); Q_=(ema(Q_) if HG else Q_)[:,:T]; m=len(Q_); W=len(range(0,T-1,20)); Z=torch.load(os.environ['CH'],weights_only=False); C=Z['C']; PHI=Z['phi']; net=RN(C,Z['resp']['r']).to(D); net.load_state_dict(Z['resp']['net']); net.eval()
k_=Chan(C,False).to(D); k_.load_state_dict(Z['model']['k']); k_.eval(); Cg,Cw=Z['model']['Cg'].to(D),Z['model']['Cw'].to(D)
KS=[int(v) for v in os.environ.get('KS','1,2,4,8,16,32').split(',')]; FS=[float(v) for v in os.environ.get('FS','1,2').split(',')]; LS=[1e-4,3e-4,1e-3]; RN_=[2,4,8,16,32,64,128]; RH=[.01,.1,1.,10.]; NB=min(128,max(1,6000//W)); o1,oN=TTC(W),TTC(W*NB); t0=time.time()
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
CS=float(os.environ['CS'])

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
GR=[tuple(float(x) for x in v.split('/')) for v in os.environ.get('GRID','').split(',') if v]
LAM=float(os.environ.get('LAM','3e-4')); k=int(os.environ.get('K0','12')); LV=[float(v) for v in os.environ.get('LV','4,6,8,10').split(',')]; NM=int(os.environ.get('NM','4096')); NC=12000; NR=5; ETA=[.4,.45,.5,.55,.6,.65,.7,.75,.8,.85]; Ns=[2**j for j in range(int(np.log2(NM))+1)]
@torch.no_grad()
def quick(l,g,lq,gq,J1,s,no,S_):
    """screen with the calibrated response (diagonal part). l,g: raw response in the eigenbasis (they define the step); lq,gq,J1: calibrated response, projected residual, its energy; no=(s2*trace, xe per unit |x|^2, saturation)"""
    W_,C_,_=S_.shape; G=lambda v:v[:,None].expand(-1,C_,-1).gather(2,S_); u=-G(g)/(G(l)+LAM); li=G(lq).clamp(min=1e-9); gi=G(gq); xu=u.square().sum(2)*no[1][:,None]; xs_=(k*s.square()*no[1])[:,None]; nz=lambda x:no[0][:,None]*x/(1+x/no[2]); st=J1[:,None]+(2*u*gi+li*u.square()).sum(2)+CS*nz(xu)
    b=gi.square()/li; nd=nz(xs_); t=(st-J1[:,None]+b.sum(2)-nd).clamp(min=1e-9); a=li*s[:,None,None]**2; f=lambda q:(a/(1+2*q*a)+b/(1+2*q*a).square()).sum(2); lo=torch.full_like(t,-15.); hi=torch.full_like(t,30.); easy=t>=(a+b).sum(2)
    for _ in range(50): md=(lo+hi)/2; hit=f(md.exp()[...,None])>t; lo,hi=torch.where(hit,md,lo),torch.where(hit,hi,md)
    q=lo.exp()[...,None]; v=1+2*q*a; lm=-.5*v.log().sum(2)-(q*b/v).sum(2); Va=(2*a.square()/v.square()+4*a*b/v**3).sum(2); br=(-(q[...,0]*t)-lm+torch.log(q[...,0]*(2*np.pi*Va).sqrt()+1))/np.log(2); return st,torch.where(easy,0*br,br)
for ci in range(m):
    if os.path.exists(f'{out}_{ci:02d}'+('_forecast.pt' if os.environ.get('DRY') else '.pt')): continue
    torch.manual_seed(ci); Q=Q_[ci:ci+1]; w1=Win(o1,Q,1); ar=torch.arange(W,device=D); U=torch.zeros(1,w1.G,35,device=D); z1=torch.zeros(W,1,w1.k,35,device=D); w1.settle(U,11); S0=w1.S; _,E=runx(w1,U,z1); e0=E[:,0]*WV.sqrt(); J0=e0.square().sum(1); g_=torch.Generator(device=D).manual_seed(500+ci); gm=torch.Generator(device=D).manual_seed(900+ci)
    with torch.no_grad(): cx=context(o1,w1,U,S0); A=net(cx)/30
    l,V=torch.linalg.eigh(A@A.transpose(1,2)); l=l.flip(1); V=V.flip(2); g=(V.transpose(1,2)@(A@e0[:,:,None]))[:,:,0]; w=Win(oN,Q,NB)
    def simu(x):
        n=x.shape[1]; x=torch.cat((x,x[:,:1].expand(-1,NB-n,-1)),1); z=torch.cat((torch.zeros(W,NB,35,device=D),x),2).view(W,NB,w1.k,35); w.S=sub(S0,ar.repeat_interleave(NB)); _,E=runx(w,U,rotxy(z,w1.h,True)*SC_); return (E*WV.sqrt()).square().sum(2)[:,:n]
    top=-(g[:,:k]/(l[:,:k]+1e-4)); s=top.norm(dim=1)/k**.5*(1-2**(-16/k))**.5
    with torch.no_grad(): s2,rh,ga=k_(cx,stats(A,e0,Cw)); aa=(k_.la-k_.la.mean()).exp()[gid].sqrt(); Aq=A*ga.sqrt()[:,None,None]*aa[None,:,None]; cnm=k_.lc.exp()[gid].mean(); xe=k*s.square()*cnm; r_=1-rh*xe/(35+xe); e1=e0*r_[:,None]; VA=V.transpose(1,2)@Aq; lq=VA.square().sum(2); gq=(VA@e1[:,:,None])[:,:,0]; J1=e1.square().sum(1); tr=(Cg.diagonal(dim1=1,dim2=2).sum(1)*k_.lc.exp()*torch.bincount(gid,minlength=len(Cg)).float().to(D)).sum()/(k_.lc.exp()*torch.bincount(gid,minlength=len(Cg)).float().to(D)).sum(); no=(s2*tr,cnm.expand(W),k_.lk.exp())
    # candidates: a live directions among the leading 24, the rest among ranks 41..140
    u_=-g/(l+LAM); gain=(-(2*u_*gq+lq*u_.square())-CS*(no[0]*no[1])[:,None]*u_.square())[:,:48].clamp(min=0)/J0[:,None]+1e-4 # forecast cost removed by each direction alone
    a_=torch.randint(1,k+1,(W,NC),device=D,generator=g_); ta=torch.rand(W,NC,1,device=D,generator=g_)*4-1; A1=(ta*gain.log()[:,None]-torch.log(-torch.log(torch.rand(W,NC,48,device=D,generator=g_).clamp(1e-9,1-1e-7)))).topk(k,2).indices; A2=48+torch.rand(W*NC,92,device=D,generator=g_).topk(k,1).indices.view(W,NC,k); S_=torch.where(torch.arange(k,device=D)<a_[...,None],A1,A2)
    st_,br=quick(l,g,lq,gq,J1,s,no,S_); et=st_/J0[:,None]; pick=torch.zeros(W,len(LV),NR,k,dtype=torch.long,device=D); ok=torch.zeros(W,dtype=torch.bool,device=D); star=torch.zeros(W,device=D)
    LVw=torch.zeros(W,len(LV),device=D)
    for i in range(W):
        bst=None
        for e_ in ETA:
            near=((et[i]/e_).log().abs()<.06)&(br[i]<10.5)&(br[i]>1); c=br[i][near]
            if len(c)<150: continue
            a0,a1=float(c.quantile(.03)),float(c.quantile(.97))
            if bst is None or a1-a0>bst[0]+.25: bst=(a1-a0,e_,a0,a1,near)
        if bst and bst[0]>=2.: lv=torch.linspace(bst[2],bst[3],len(LV),device=D); LVw[i]=lv; pick[i]=S_[i][torch.stack([torch.where(bst[4],(br[i]-v).abs(),9e9*torch.ones_like(br[i])).topk(NR,largest=False).indices for v in lv])]; ok[i]=True; star[i]=bst[1]
    P_c=pick.view(W,-1,k); BB=[V.gather(2,P_c[:,j][:,None].expand(-1,140,-1)) for j in range(P_c.shape[1])]; gg=[g.gather(1,P_c[:,j]) for j in range(P_c.shape[1])]; ll=[l.gather(1,P_c[:,j]) for j in range(P_c.shape[1])]; stp=torch.stack([-(B@(a/(b+LAM))[:,:,None])[:,:,0] for B,a,b in zip(BB,gg,ll)],1)
    fs=torch.cat([fore(cx,A,e0,None,gm,xs=stp[:,j:j+1]) for j in range(stp.shape[1])],1); fT=fs[...,0]+CS*fs[...,1]; cb=torch.stack([closed(cx,A,e0,B.transpose(1,2)*s[:,None,None],fT[:,j:j+1],gm=gm)[:,0,1] for j,B in enumerate(BB)],1).view(W,len(LV),NR); fe=(fT/J0[:,None]).view(W,len(LV),NR)
    # among the refined candidates: eta closest to the common value, bits closest to the level
    mid=fe.flatten(1).median(1).values; sc=(fe/mid[:,None,None]).log().abs()/.05+(cb-LVw[:,:,None]).abs(); j_=sc.argmin(2); jj=j_+torch.arange(len(LV),device=D)*NR; gt=lambda x:x.gather(1,jj)
    R=[torch.stack([BB[int(jj[i,q])][i].T*s[i] for i in range(W)]) for q in range(len(LV))]; X=torch.stack([stp[torch.arange(W),jj[:,q]] for q in range(len(LV))],1); FO=[fore(cx,A,e0,r,gm,n_=NM,Ns=Ns).cpu() for r in R]
    K2=int(os.environ.get('K2','8')); TAU=[float(v) for v in os.environ.get('TAU','-1,-.5,0,.5,1').split(',')]; l2=l[:,:K2]; x2=-(V[:,:,:K2]@(g[:,:K2]/(l2+LAM))[:,:,None])[:,:,0]; sp2=[(l2/l2.mean(1,keepdim=True))**t for t in TAU]; sp2=[(v/v.mean(1,keepdim=True)).sqrt()*(x2.norm(dim=1)/K2**.5*(1-2**(-16/K2))**.5)[:,None] for v in sp2]; R2=[V[:,:,:K2].transpose(1,2)*v[:,:,None] for v in sp2]; fs2=fore(cx,A,e0,None,gm,xs=x2[:,None])[:,0]; FO2=[fore(cx,A,e0,r,gm,n_=NM,Ns=Ns).cpu() for r in R2]
    GF={}; RC.clear()
    for mm,ps in GR: GF[(mm,ps)]=dict(step2=step2(cx,A,e0,x2[:,None],mm)[:,0].cpu(),step=step2(cx,A,e0,X,mm).cpu(),fore2=[fore2(cx,A,e0,r,gm,mm,ps,Ns,n_=NM).cpu() for r in R2],fore=[fore2(cx,A,e0,r,gm,mm,ps,Ns,n_=NM).cpu() for r in R])
    rec=dict(GF=GF,K2=K2,TAU=TAU,fstep2=fs2.cpu(),fore2=FO2,spread2=torch.stack(sp2,1).cpu(),l2=l2.cpu(),ok=ok.cpu(),LVw=LVw.cpu(),star=star.cpu(),k=k,LV=LV,CS=CS,cs2=fs.gather(1,jj[...,None].expand(-1,-1,2)).cpu(),feta=gt(fe.flatten(1)).cpu(),cb=gt(cb.flatten(1)).cpu(),fore=FO,J0=J0.cpu(),s=s.cpu(),lam=torch.stack([torch.stack([ll[int(jj[i,q])][i] for i in range(W)]) for q in range(len(LV))],1).cpu(),slen=X.norm(dim=2).cpu()); torch.save(rec,f'{out}_{ci:02d}_forecast.pt')
    if os.environ.get('DRY'): print('range of eta and bits over candidates',[[round(float(x),2) for x in v.flatten().quantile(torch.tensor([.02,.1,.5,.9,.98],device=D))] for v in (et[:,::8],br[:,::8])]); print(ci,'windows usable',int(ok.sum()),'forecast eta',(rec['feta'][rec['ok']].mean(0)).tolist(),'closed bits',rec['cb'][rec['ok']].mean(0).tolist(),f's {time.time()-t0:.0f}',flush=True); continue
    mst=simu(torch.cat((X,x2[:,None]),1)); ms=[]; draw=lambda r:order(torch.cat([simu(torch.randn(W,NB,r.shape[1],device=D,generator=g_)@r) for _ in range((NM+NB-1)//NB)],1)[:,:NM],Ns).cpu()
    ms=[draw(r) for r in R]; ms2=[draw(r) for r in R2]
    rec.update(step=mst[:,:-1].cpu(),step2=mst[:,-1].cpu(),meas=ms,meas2=ms2); torch.save(rec,f'{out}_{ci:02d}.pt'); print(ci,'usable',int(ok.sum()),f's {time.time()-t0:.0f}',flush=True)
print('JOB_OK')
