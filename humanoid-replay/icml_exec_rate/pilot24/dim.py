"""value of one error trajectory in bits against the number of controllable command directions k (design probe).
Search and step are confined to the same k directions of a window: the top-k eigenvectors of A(c)A(c)' (edit directions with the largest predicted effect, chosen before any edited rollout).
search = N(0, s^2 I_k) in these directions, scored only; s = f * |u_k|/sqrt(k) * sqrt(1-2^(-2B/k)), B = 8 bits (scale of Theorem 2; u_k = the undamped-ish step, only its LENGTH is told to the search)
usage: dim.py first m Tclip T out K        env TRK=h second tracker, CH channel file, SRC=file.npz other motions"""
import os,sys; P_='/data/private/user8/opensource/icml_exec_rate/'; sys.path[:0]=[P_+'pilot22',P_+'pilot20']; ARG=sys.argv; sys.argv=['x','r','n','o']; cwd=os.getcwd(); os.chdir(P_+'pilot22')
from chan3 import Chan,stats,gid,OH; from riv import order; from rn import RN; from rj import *; from gd import context
sys.argv=ARG; first,m,TC,T=map(int,sys.argv[1:5]); out=cwd+'/'+sys.argv[5]; K=int(sys.argv[6]); HG=os.environ.get('TRK')=='h'
if HG: sys.path.insert(0,P_+'pilot11'); from hg import HTTC,ema; TTC=HTTC
Q_=fresh(first,m,TC); Q_=(ema(Q_) if HG else Q_)[:,:T]; m=len(Q_); W=len(range(0,T-1,20)); Z=torch.load('c4h.pt' if HG else 'c4.pt',weights_only=False); C=Z['C']; PHI=Z['phi']; net=RN(C,Z['resp']['r']).to(D); net.load_state_dict(Z['resp']['net']); net.eval()
k_=Chan(C,False).to(D); k_.load_state_dict(Z['model']['k']); k_.eval(); Cg,Cw=Z['model']['Cg'].to(D),Z['model']['Cw'].to(D)
KS=[int(v) for v in os.environ.get('KS','1,2,4,8,16,32,140').split(',')]; FS=[float(v) for v in os.environ.get('FS','.5,1,2').split(',')]; LS=[1e-4,3e-4,1e-3]; Ns=[2**j for j in range(int(np.log2(K))+1)]; NB=min(128,max(1,6000//W)); o1,oN=TTC(W),TTC(W*NB); t0=time.time()
@torch.no_grad()
def fore(cx,A,e0,R,gm,n_=1024,reps=4,xs=None):
    """channel forecast for proposals x = randn @ R (R [W,k,140]); xs: fixed edits [W,n,140] -> expected cost of each"""
    s2,rh,ga=k_(cx,stats(A,e0,Cw)); a=(k_.la-k_.la.mean()).exp()[gid].sqrt(); cn=k_.lc.exp(); Aq=A*ga.sqrt()[:,None,None]*a[None,:,None]; P=(R.square().sum(1)@OH) if xs is None else (xs.square().mean(1)@OH); xe=(P@cn).clamp(min=1e-12); s=s2/(1+xe/k_.lk.exp()); Cv=torch.einsum('wg,gab->wab',P*cn/xe[:,None],Cg); l,V=torch.linalg.eigh(Cv); Lw=(V*l.clamp(min=0).sqrt()[:,None]).transpose(1,2); r_=1-rh*xe/(35+xe); fc=[]
    if xs is not None: ne=(xs.square()@OH)@cn; mu=(e0*r_[:,None])[:,None]+xs@Aq; return mu.square().sum(2)+ne*s[:,None]*Cv.diagonal(dim1=1,dim2=2).sum(1)[:,None]
    for _ in range(reps):
        mu=e0*r_[:,None]+(torch.randn(W,1,420,device=D,generator=gm)@Lw)[:,0]*(s*PHI*xe).sqrt()[:,None]; x=torch.randn(W,n_,R.shape[1],device=D,generator=gm)@R; ne=((x.square()@OH)@cn)[:,:,None].sqrt(); y=(mu[:,None]+x@Aq+(torch.randn(W,n_,420,device=D,generator=gm)@Lw)*ne*(s*(1-PHI)).sqrt()[:,None,None]).square().sum(2); fc.append(order(y,Ns))
    return torch.stack(fc).mean(0)
for ci in range(m):
    torch.manual_seed(ci); Q=Q_[ci:ci+1]; w1=Win(o1,Q,1); ar=torch.arange(W,device=D); U=torch.zeros(1,w1.G,35,device=D); z1=torch.zeros(W,1,w1.k,35,device=D); w1.settle(U,11); S0=w1.S; _,E=runx(w1,U,z1); e0=E[:,0]*WV.sqrt(); J0=e0.square().sum(1); g_=torch.Generator(device=D).manual_seed(500+ci); gm=torch.Generator(device=D).manual_seed(900+ci); rec={}
    with torch.no_grad(): cx=context(o1,w1,U,S0); A=net(cx)/30
    l,V=torch.linalg.eigh(A@A.transpose(1,2)); l=l.flip(1); V=V.flip(2); w=Win(oN,Q,NB)
    def simu(x):
        n=x.shape[1]; x=torch.cat((x,x[:,:1].expand(-1,NB-n,-1)),1); z=torch.cat((torch.zeros(W,NB,35,device=D),x),2).view(W,NB,w1.k,35); w.S=sub(S0,ar.repeat_interleave(NB)); _,E=runx(w,U,rotxy(z,w1.h,True)*SC_); return (E*WV.sqrt()).square().sum(2)[:,:n]
    st={}
    for k in KS: B=V[:,:,:k]; g=(B.transpose(1,2)@(A@e0[:,:,None]))[:,:,0]; st[k]=torch.stack([-(B@(g/(l[:,:k]+q))[:,:,None])[:,:,0] for q in LS],1)
    xs=torch.cat([st[k] for k in KS],1); mst=simu(xs).view(W,len(KS),len(LS)); fst=fore(cx,A,e0,None,gm,xs=xs).view(W,len(KS),len(LS))
    for i,k in enumerate(KS):
        ln=st[k][:,0].norm(dim=1)
        for f in FS:
            R=V[:,:,:k].transpose(1,2)*(f*ln/k**.5*(1-2**(-16/k))**.5)[:,None,None]; fc=fore(cx,A,e0,R,gm); y=torch.cat([simu(torch.randn(W,NB,k,device=D,generator=g_)@R) for _ in range((K+NB-1)//NB)],1)[:,:K]; rec[(k,f)]=dict(fore=fc.cpu(),meas=order(y,Ns).cpu(),y=y.half().cpu() if K<=1024 else None)
    torch.save(dict(rec=rec,step=mst.cpu(),fstep=fst.cpu(),J0=J0.cpu(),l=l.cpu(),e0=e0.cpu(),KS=KS,FS=FS,LS=LS,Ns=Ns,len={k:st[k].norm(dim=2).cpu() for k in KS}),f'{out}_{ci:02d}.pt'); print(ci,f's {time.time()-t0:.0f}',flush=True)
print('JOB_OK')
