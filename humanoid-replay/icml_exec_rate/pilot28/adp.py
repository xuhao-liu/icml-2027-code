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

"""the best score-only rival we can build: it knows the learned response (directions, curvature, damping) and only lacks the projected residual, which it estimates from score differences C(+r u_i)-C(-r u_i) = 4 r g_i in the k leading directions; n_i pairs per direction. env NOISY=1: every rollout starts from the state of another replay of the motion (start noise 1e-3), as on hardware; else all rollouts share one exact snapshot.
usage: adp.py first m Tclip T out     env K0"""
k=int(os.environ.get('K0','12')); LAM=3e-4; AL=[.03,.1,.3,1.]; PR=[1,2,4,8,16,32]; NOISY=int(os.environ.get('NOISY','0')); SH=[1.,.7,.4]; RS=32
for ci in range(m):
    if os.path.exists(f'{out}_{ci:02d}.pt'): continue
    torch.manual_seed(ci); Q=Q_[ci:ci+1]; w1=Win(o1,Q,1); ar=torch.arange(W,device=D); U=torch.zeros(1,w1.G,35,device=D); z1=torch.zeros(W,1,w1.k,35,device=D); SS=[]; EE=[]
    w1.settle(U,11); base=w1.S; gn=torch.Generator(device=D).manual_seed(77+ci); cp=lambda S:{q:({a:b.clone() for a,b in v.items()} if q=='C' else (v.clone() if torch.is_tensor(v) else v)) for q,v in S.items()}
    for r in range(RS if NOISY else 1):
        w1.S=cp(base)
        if NOISY:
            for _ in range(3): w1.S=cp(w1.S); w1.S['qp'][:,7:]+=1e-3*torch.randn(W,29,device=D,generator=gn); w1.run(U,z1)
        S_=cp(w1.S); _,E=runx(w1,U,z1); SS.append(S_); EE.append(E[:,0]*WV.sqrt())
    EE=torch.stack(EE,1); S0=SS[0]; w1.S=S0; e0=EE[:,0]; J0=EE.square().sum(2).mean(1); g_=torch.Generator(device=D).manual_seed(500+ci)
    with torch.no_grad(): cx=context(o1,w1,U,S0); A=net(cx)/30
    l,V=torch.linalg.eigh(A@A.transpose(1,2)); l=l.flip(1)[:,:k]; V=V.flip(2)[:,:,:k]; w=Win(oN,Q,NB); gv=(V.transpose(1,2)@(A@e0[:,:,None]))[:,:,0]; st=lambda gh:-(V@(gh/(l+LAM))[:,:,None])[:,:,0]; x1=st(gv); R=x1.norm(dim=1)
    SK={}
    if NOISY:
        for q,v in S0.items():
            if q=='C': SK.update({('C',a):torch.stack([x['C'][a] for x in SS]) for a in v})
            else: SK[q]=torch.stack([x[q] for x in SS])
    def pick():
        """start states of NB rollouts per window: one snapshot, or a random replay each"""
        if not NOISY: return sub(S0,ar.repeat_interleave(NB))
        r=torch.randint(RS,(W*NB,),device=D,generator=g_); i=ar.repeat_interleave(NB); return {q:({a:SK['C',a][r,i] for a in v} if q=='C' else SK[q][r,i]) for q,v in S0.items()}
    def simu(x):
        n=x.shape[1]; o=[]
        for c in x.split(NB,1): n_=c.shape[1]; c=torch.cat((c,c[:,:1].expand(-1,NB-n_,-1)),1); z=torch.cat((torch.zeros(W,NB,35,device=D),c),2).view(W,NB,w1.k,35); w.S=pick(); _,E=runx(w,U,rotxy(z,w1.h,True)*SC_); o.append((E*WV.sqrt()).square().sum(2)[:,:n_])
        return torch.cat(o,1)
    M=8 if NOISY else 1; rep=lambda x:simu(x.repeat_interleave(M,1)).view(W,-1,M).mean(2); one=rep(torch.stack([x1*f for f in SH],1)); 
    if NOISY: Xn=torch.stack([st((V.transpose(1,2)@(A@EE[:,r,:,None]))[:,:,0]) for r in range(8)],1); one=torch.stack([simu(Xn*f).mean(1) for f in SH],1)
    res=torch.zeros(W,len(AL),len(PR),len(SH)); dirs=V.transpose(1,2) # [W,k,140]
    for ia,al in enumerate(AL):
        r=al*R; n=PR[-1]; P_=dirs[:,:,None]*r[:,None,None,None]; pl=simu(P_.expand(-1,-1,n,-1).reshape(W,k*n,140)).view(W,k,n); mi=simu(-P_.expand(-1,-1,n,-1).reshape(W,k*n,140)).view(W,k,n); d=(pl-mi)/(4*r[:,None,None])
        gh=torch.stack([st(d[:,:,:p].mean(2)) for p in PR],1); res[:,ia]=torch.stack([rep(gh*f) for f in SH],2).cpu()
        if not NOISY: gh1=st(d[:,:,0]); 
    dv=EE-EE.mean(1,keepdim=True); nz=dv.square().sum((1,2))/max(1,RS-1) if NOISY else torch.zeros(W); B_=V.transpose(1,2)@A; B_=B_/B_.norm(dim=2,keepdim=True); nc=((dv@B_.transpose(1,2)).square().sum((1,2))/max(1,RS-1)) if NOISY else torch.zeros(W); vc=(EE.mean(1)[:,None]*B_).sum(2).square()
    torch.save(dict(one=one.cpu(),res=res,J0=J0.cpu(),AL=AL,PR=PR,SH=SH,k=k,noise=nz.cpu(),noise_ctrl=nc.cpu(),ctrl=vc.cpu(),l=l.cpu(),R=R.cpu(),EE=EE.cpu() if NOISY else None,A=A.cpu() if NOISY else None),f'{out}_{ci:02d}.pt'); ok=J0<.1; f=lambda v:float(v[ok.to(v.device)].mean())*1e4
    print(ci,f'start {f(J0):.1f} noise {f(nz):.2f} of it controllable {f(nc):.2f} | controllable error {f(vc.sum(1)):.1f} | one trajectory {[round(f(one[:,j]),1) for j in range(len(SH))]} | scores: rows probe size, columns pairs per direction',[[round(min(f(res[:,a,p,j]) for j in range(len(SH))),1) for p in range(len(PR))] for a in range(len(AL))],f's {time.time()-t0:.0f}',flush=True)
print('JOB_OK')
