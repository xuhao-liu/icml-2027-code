"""forecast test: does the response model learned offline predict what a search with N rollouts will reach, before any search is run?
usage: fc.py first m Tclip T out draws       clips = numbers first.. of the list of clips of at least Tclip frames, first T frames used. TRK=h : Humanoid-GPT (env var), RESP, CE, LAM files
One window = 0.4 s start, 0.8 s horizon, start states fixed at the unedited run; candidates edit the window's own knots b+1..b+4.
measured  : expected cost of the best of N draws in the simulator (order statistics over all draws)
forecast  : the same number with the cost |e + x A|^2, e = error of one unedited run, A = response network (no search rollouts used)
bound     : least expected cost of ANY rule that picks one of N independent draws: min E|e + x A|^2 subject to KL(p|q) <= log2 N - (1-1/N)/ln 2 bits, per window (tilted Gaussian)"""
import os,sys; sys.path[:0]=['/data/private/user8/opensource/icml_exec_rate/pilot22','/data/private/user8/opensource/icml_exec_rate/pilot20']; os.chdir('/data/private/user8/opensource/icml_exec_rate/pilot22')
from rj import *
first,m,TC,T=map(int,sys.argv[1:5]); out=sys.argv[5]; K=int(sys.argv[6]); HG=os.environ.get('TRK')=='h'
if HG: sys.path.insert(0,'/data/private/user8/opensource/icml_exec_rate/pilot11'); from hg import HTTC,ema; TTC=HTTC
Q_=fresh(first,m,TC); Q_=(ema(Q_) if HG else Q_)[:,:T]; m=len(Q_); W=len(range(0,T-1,20)); IX=slice(3*35,7*35); 
from gd import context; from rn import loadnet as ln
net=ln(os.environ.get('RESP','../pilot20/rnw.pt')); _a=sys.argv; sys.argv=['x','r','n','o']; from chan import Head; sys.argv=_a; nz=torch.load(os.environ.get('NZ','ch.pt')); HD=Head(nz['C']).to(D); HD.load_state_dict(nz['head']); HD.eval(); CR=torch.load(os.environ.get('CR','cr.pt')); lw,Vw=torch.linalg.eigh(nz['Cw'].to(D).float()); Lw=Vw*lw.clamp(min=0).sqrt(); xs=[]
@torch.no_grad()
def M(c): return net(c)/30
c,e=[],[]
import glob
for f_ in sorted(glob.glob(os.environ.get('RD','../pilot20/rd')+'/*.pt')): z_=torch.load(f_); ok=((z_[3]//100)%20==7)&(z_[3]%100==0); c.append(z_[0][ok]); e.append(z_[2][ok][:,0].float()/30)
c,e=torch.cat(c).to(D),torch.cat(e).to(D)
for i in torch.arange(len(c)).split(256):
    A=M(c[i.to(D)]); ei=e[i.to(D)]; x=-torch.linalg.solve(A@A.transpose(1,2)+1e-3*torch.eye(140,device=D),A@ei[:,:,None])[:,:,0]; xs.append(x/ei.norm(dim=1,keepdim=True).clamp(min=1e-3))
xs=torch.cat(xs); C=xs.T@xs/len(xs); l,V=torch.linalg.eigh(C); Rt=V*l.clamp(min=0).sqrt()
def bon(y,Ns):
    s=y.sort(1).values.double(); K_=y.shape[1]; o_=[]; k=torch.arange(K_,device=D,dtype=torch.double); lgK=torch.lgamma(torch.tensor(K_+1.,dtype=torch.double,device=D))
    for N in Ns: lg=torch.lgamma(K_-k)-torch.lgamma((K_-k-N+1).clamp(min=.5))-(lgK-torch.lgamma(torch.tensor(K_-N+1.,dtype=torch.double,device=D))); o_.append((s*torch.where(k<=K_-N,(lg+np.log(N)).exp(),torch.zeros_like(k))).sum(1))
    return torch.stack(o_,1)
def bound(e,B,Ns):
    """x = r Rt', r ~ N(0,I), B = Rt'A per window [n,140,420]"""
    l,V=torch.linalg.eigh((B@B.transpose(1,2)).double()); l=l.clamp(min=0); g=(V.transpose(1,2)@(B@e[:,:,None]).double())[:,:,0]; J0=e.double().square().sum(1); out_=[]
    def at(b): s=1/(1+2*b*l); mu=-2*b*g*s; return J0+(2*mu*g+mu*mu*l+s*l).sum(1),.5*(s+mu*mu-1-s.log()).sum(1)/np.log(2)
    for N in Ns:
        R=np.log2(N)-(1-1/N)/np.log(2); lo=torch.full((len(e),1),-12.,device=D,dtype=torch.double); hi=torch.full_like(lo,25.)
        for _ in range(60): md=(lo+hi)/2; k=at(md.exp())[1][:,None]; lo,hi=torch.where(k<R,md,lo),torch.where(k<R,hi,md)
        out_.append(at(lo.exp())[0] if N>1 else at(torch.zeros_like(lo))[0])
    return torch.stack(out_,1)
Ns=[n for n in (1,2,4,8,16,32,64,128,256,512,1024) if n<=K]; NB=min(128,max(1,6000//W)); o1,oN=TTC(W),TTC(W*NB); t0=time.time(); R={}; LS=[1e-4,3e-4,1e-3,3e-3,1e-2]
for ci in range(m):
    Q=Q_[ci:ci+1]; w1=Win(o1,Q,1); w=Win(oN,Q,NB); ar=torch.arange(W,device=D); U=torch.zeros(1,w1.G,35,device=D); z1=torch.zeros(W,1,w1.k,35,device=D); w1.settle(U,11); S0=w1.S; _,E=runx(w1,U,z1); e0=E[:,0]*WV.sqrt(); A=M(context(o1,w1,U,S0)); g_=torch.Generator(device=D).manual_seed(100+ci); sc=e0.norm(dim=1); J0=e0.square().sum(1)
    with torch.no_grad(): cx=context(o1,w1,U,S0); ns=((HD(cx,J0)+nz['off']).exp()*nz['cal']).sqrt()[:,None,None]
    x2=lambda x:x.square().sum(2,keepdim=True); wc=(torch.randn(W,1,420,device=D,generator=g_)@Lw.T)*CR['phi']**.5
    def lin_(x): n2=x2(x); wi=(torch.randn(*x.shape[:2],420,device=D,generator=g_)@Lw.T)*(1-CR['phi'])**.5; return (e0[:,None]*(1-CR['a']*n2/(CR['b']+n2))+x@A+ns*n2.sqrt()*(wc+wi)).square().sum(2)
    def simu(x):
        n=x.shape[1]; x=torch.cat((x,x[:,:1].expand(-1,NB-n,-1)),1); z=torch.cat((torch.zeros(W,NB,35,device=D),x),2).view(W,NB,w1.k,35); w.S=sub(S0,ar.repeat_interleave(NB)); _,E=runx(w,U,rotxy(z,w1.h,True)*SC_); return (E*WV.sqrt()).square().sum(2)[:,:n]
    for nm in ('present','present/2','matched'):
        sim=[];lin=[];quiet=[];XX=[]
        for b in range((K+NB-1)//NB): r=torch.randn(W,NB,140,device=D,generator=g_); x=r if nm=='present' else .5*r if nm=='present/2' else (r@Rt.T)*sc[:,None,None]; sim.append(simu(x)); lin.append(lin_(x)); quiet.append((e0[:,None]+x@A).square().sum(2)); XX.append(x)
        sim,lin,quiet=torch.cat(sim,1)[:,:K],torch.cat(lin,1)[:,:K],torch.cat(quiet,1)[:,:K]; X_=torch.cat(XX,1)[:,:K]; el=[]
        for tb in (sim,lin): # mean of the best 9 of 40, 8 disjoint groups
            ng=min(8,K//40); i=tb[:,:ng*40].view(W,ng,40).topk(9,2,largest=False).indices+40*torch.arange(ng,device=D)[None,:,None]; mx=torch.gather(X_,1,i.flatten(1)[:,:,None].expand(-1,-1,140)).view(W,ng,9,140).mean(2); el.append(mx)
        em=simu(el[0]).mean(1); ef=torch.stack([lin_(el[1]) for _ in range(8)]).mean((0,2)); B=A if nm=='present' else .5*A if nm=='present/2' else (Rt.T@A)*sc[:,None,None]; R.setdefault(nm,[]).append((J0,bon(sim,Ns),bon(lin,Ns),bon(quiet,Ns),bound(e0,B,Ns),torch.stack((em,ef),1)))
    st=torch.stack([-torch.linalg.solve(A@A.transpose(1,2)+l_*torch.eye(140,device=D),A@e0[:,:,None])[:,:,0] for l_ in LS],1); R.setdefault('step',[]).append((J0,simu(st),torch.stack([lin_(st) for _ in range(32)]).mean(0),st.square().sum(2)))
    if ci in (m//2-1,m-1):
        KEEP=torch.cat([a[0] for a in R['step']])<.1; sel=lambda y:y[KEEP]
        f=lambda a:' '.join(f'{y:6.1f}' for y in (a.double().mean(0)*1e4).tolist()); print(f'clips {ci+1} windows {len(KEEP)} kept {int(KEEP.sum())} mean cost cm^2, start {float(sel(torch.cat([a[0] for a in R["step"]])).mean())*1e4:.1f}   s {time.time()-t0:.0f}'); print('best of N             '+' '.join(f'{n:6d}' for n in Ns))
        for nm in ('present','present/2','matched'):
            for t_,j in (('measured',1),('forecast',2),('no noise',3),('bound',4)): print(f'  {nm:10s} {t_:9s} '+f(sel(torch.cat([a[j] for a in R[nm]]))))
            print(f'  {nm:10s} mean of the best 9 of 40: measured, forecast '+f(sel(torch.cat([a[5] for a in R[nm]]))))
        print('  one step, damping',LS,': measured',f(sel(torch.cat([a[1] for a in R['step']]))),'| forecast',f(sel(torch.cat([a[2] for a in R['step']]))),'| |x|^2',f(torch.cat([a[3] for a in R['step']])/1e4),'| best of them',f(torch.cat([a[1] for a in R['step']]).min(1,keepdim=True).values),flush=True); torch.save(dict(R={k:[tuple(y.cpu() for y in x) for x in v_] for k,v_ in R.items()},Ns=Ns),out)
print('JOB_OK')
