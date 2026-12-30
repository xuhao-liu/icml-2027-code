import os,sys; P_='/data/private/user8/opensource/icml_exec_rate/'; sys.path[:0]=[P_+'pilot22',P_+'pilot20']; ARG=sys.argv; sys.argv=['x','r','n','o']; cwd=os.getcwd(); os.chdir(P_+'pilot22')
from chan3 import Chan,stats,gid,OH; from riv import order; from rn import RN; from rj import *; from gd import context
sys.argv=ARG; first,m,TC,T=map(int,sys.argv[1:5]); out=cwd+'/'+sys.argv[5]; K=int(sys.argv[6]); HG=os.environ.get('TRK')=='h'
if HG: sys.path.insert(0,P_+'pilot11'); from hg import HTTC,ema; TTC=HTTC

def other(f,first,m,T,seed=11):
    """clips of another file: long enough, torso pitch below 60 degrees, at most one third per category if categories exist; fixed shuffle"""
    z=np.load(L+f); n=z['n']; s0=np.cumsum(n)-n; q=z['q']; O=[i for i in np.flatnonzero(n>=T+5) if np.abs(2*(q[s0[i]:s0[i]+T,3]*q[s0[i]:s0[i]+T,5]-q[s0[i]:s0[i]+T,4]*q[s0[i]:s0[i]+T,6])).max()<np.sin(np.pi/3)]; O=np.array(O); np.random.default_rng(seed).shuffle(O); print(f,'clips long enough',len(O),{c:int((z['cat'][O]==c).sum()) for c in np.unique(z['cat'])} if 'cat' in z.files else '',flush=True); O=O[first:first+m]; print('used',O.tolist(),flush=True); return torch.tensor(np.stack([q[s0[i]:s0[i]+T] for i in O]).astype('f')).to(D)
Q_=other(os.environ['SRC'],first,m,TC) if os.environ.get('SRC') else fresh(first,m,TC); Q_=(ema(Q_) if HG else Q_)[:,:T]; m=len(Q_); W=len(range(0,T-1,20)); Z=torch.load(os.environ['CH'],weights_only=False); C=Z['C']; PHI=Z['phi']; net=RN(C,Z['resp']['r']).to(D); net.load_state_dict(Z['resp']['net']); net.eval()
k_=Chan(C,False).to(D); k_.load_state_dict(Z['model']['k']); k_.eval(); Cg,Cw=Z['model']['Cg'].to(D),Z['model']['Cw'].to(D)
KS=[int(v) for v in os.environ.get('KS','1,2,4,8,16,32').split(',')]; FS=[float(v) for v in os.environ.get('FS','1,2').split(',')]; LS=[1e-4,3e-4,1e-3]; RN_=[2,4,8,16,32,64,128]; RH=[.01,.1,1.,10.]; Ns=[2**j for j in range(int(np.log2(K))+1)]; NB=min(128,max(1,6000//W)); o1,oN=TTC(W),TTC(W*NB); t0=time.time()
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

"""spectrum probe, forecasts only: random k-subsets of the leading eigenvectors of AA', common proposal spread per window; how far apart are the forecast bits at equal forecast eta?"""
LAM=3e-4; M=int(os.environ.get('MM','48')); NC=int(os.environ.get('NC','2000'))
@torch.no_grad()
def quick(l,g,J0,s,S_,nz):
    """noise-light screen. l [W,140] eigenvalues, g [W,140] = V'Ae0, S_ [W,C,k] index sets, s [W] spread, nz [W] extra expected mismatch cost. returns eta of the damped step and -log2 P(draw reaches it)"""
    W_,C_,k=S_.shape; li=l[:,None].expand(-1,C_,-1).gather(2,S_); gi=g[:,None].expand(-1,C_,-1).gather(2,S_); u=-gi/(li+LAM); st=J0[:,None]+(2*u*gi+li*u.square()).sum(2)+nz[:,None]
    base=J0[:,None]-(gi.square()/li.clamp(min=1e-9)).sum(2)+nz[:,None]; t=(st-base).clamp(min=1e-9); a=li*s[:,None,None]**2; b=(gi.square()/li.clamp(min=1e-9)) # cost-base = sum (sqrt(a) z + sqrt(b))^2
    f=lambda q:(a/(1+2*q*a)+b/(1+2*q*a).square()).sum(2); lo=torch.full_like(t,-15.); hi=torch.full_like(t,25.)
    for _ in range(50): md=(lo+hi)/2; hit=f(md.exp()[...,None])>t; lo,hi=torch.where(hit,md,lo),torch.where(hit,hi,md)
    q=lo.exp()[...,None]; v=1+2*q*a; lm=-.5*v.log().sum(2)-(q*b/v).sum(2); R=-(q[...,0]*t)-lm; Va=(2*a.square()/v.square()+4*a*b/v**3).sum(2); br=R+torch.log(q[...,0]*(2*np.pi*Va).sqrt()+1); return st/J0[:,None],br/np.log(2),R/np.log(2)
if __name__=='__main__':
    KS=[int(v) for v in os.environ.get('KS','4,8,16').split(',')]
    for ci in range(m):
        torch.manual_seed(ci); Q=Q_[ci:ci+1]; w1=Win(o1,Q,1); U=torch.zeros(1,w1.G,35,device=D); z1=torch.zeros(W,1,w1.k,35,device=D); w1.settle(U,11); S0=w1.S; _,E=runx(w1,U,z1); e0=E[:,0]*WV.sqrt(); J0=e0.square().sum(1); g_=torch.Generator(device=D).manual_seed(500+ci)
        with torch.no_grad(): cx=context(o1,w1,U,S0); A=net(cx)/30
        l,V=torch.linalg.eigh(A@A.transpose(1,2)); l=l.flip(1); V=V.flip(2); g=(V.transpose(1,2)@(A@e0[:,:,None]))[:,:,0]
        if ci==0: print('eigenvalues (median over windows) at 1,2,4,8,16,32,48,64:',' '.join(f'{float(l[:,i-1].median()):.2e}' for i in (1,2,4,8,16,32,48,64)))
        for k in KS:
            u8=(g[:,:k]/(l[:,:k]+1e-4)).norm(dim=1); s=u8/k**.5*(1-2**(-16/k))**.5; pw=torch.arange(1,M+1,device=D).float()**-1.; S_=torch.multinomial(pw.expand(W*NC,-1),k,generator=g_).view(W,NC,k); et,br,R=quick(l,g,J0,s,S_,.05*J0); tp=quick(l,g,J0,s,torch.arange(k,device=D).expand(W,1,k),.05*J0)
            o=[]
            for lo,hi in ((.2,.3),(.3,.4),(.4,.5),(.5,.6),(.6,.7),(.7,.8)):
                w=(et>=lo)&(et<hi); d=[]
                for i in range(W):
                    c=br[i][w[i]]
                    if len(c)>=20: d.append([float(c.quantile(.05)),float(c.quantile(.95))])
                d=np.array(d).reshape(-1,2); o.append(f'{lo:.1f}-{hi:.1f}: {len(d)}w {d[:,0].mean() if len(d) else 0:.1f}..{d[:,1].mean() if len(d) else 0:.1f}')
            print(ci,'k',k,'top-k eta',round(float(tp[0].mean()),2),'bits',round(float(tp[1].mean()),1),'| eta band: windows, 5..95% bits |',' | '.join(o),flush=True)
