"""best of N draws in the simulator, start states fixed: the present codebook (independent spread) against a codebook matched to the distribution of corrections; both against what the response model predicts.
usage: cb.py first m T out draws      windows' own knots b+1..b+4; measured cost of the best of N by exact order statistics over all draws"""
from rj import *
first,m,T=map(int,sys.argv[1:4]); out=sys.argv[4]; K=int(sys.argv[5]); Q_=fresh(first,m,T); m=len(Q_); W=len(range(0,T-1,20)); IX=slice(3*35,7*35); M=JR('rj2.pt'); LAMB=float(os.environ.get('LB','1e-3'))
# matched codebook: second moment of the damped corrections of held-out training windows, edit divided by the window's own rms error
c,e,g=torch.load('ce.pt'); ok=(g//100%20==7)&(g%100==0); c,e=c[ok].to(D),e[ok].to(D); xs=[]
for i in torch.arange(len(c)).split(256):
    A=M(c[i.to(D)])[:,IX]; ei=e[i.to(D)]; x=-torch.linalg.solve(A@A.transpose(1,2)+LAMB*torch.eye(140,device=D),A@ei[:,:,None])[:,:,0]; xs.append(x/ei.norm(dim=1,keepdim=True))
xs=torch.cat(xs); C=xs.T@xs/len(xs); l,V=torch.linalg.eigh(C); l=l.flip(0).clamp(min=0); V=V.flip(1); print('spectrum of corrections, share of the first 1,2,4,8,16,32 directions',[round(float(l[:k].sum()/l.sum()),2) for k in (1,2,4,8,16,32)],flush=True); Rt=V.flip(1)*l.flip(0).sqrt()
def bon(y,Ns): # y [n,K] costs of draws, expected minimum of N draws without replacement
    s=y.sort(1).values.double(); K_=y.shape[1]; o_=[]
    for N in Ns:
        k=torch.arange(K_,device=D,dtype=torch.double); lg=torch.lgamma(K_-k)-torch.lgamma((K_-k-N+1).clamp(min=.5))-(torch.lgamma(torch.tensor(K_+1.,dtype=torch.double))-torch.lgamma(torch.tensor(K_-N+1.,dtype=torch.double))); w=torch.where(k<=K_-N,(lg+np.log(N)).exp(),torch.zeros_like(k)); o_.append((s*w).sum(1))
    return torch.stack(o_,1)
Ns=[n for n in (1,2,4,8,16,32,64,128,256,512,1024) if n<=K]; NB=max(1,4096//W); NB=min(NB,128); o1,oN=TTC(W),TTC(W*NB); res={}; t0=time.time(); R={}
for ci in range(m):
    Q=Q_[ci:ci+1]; w1=Win(o1,Q,1); w=Win(oN,Q,NB); ar=torch.arange(W,device=D); U=torch.zeros(1,w1.G,35,device=D); z1=torch.zeros(W,1,w1.k,35,device=D); w1.settle(U,11); S0=w1.S; _,E=runx(w1,U,z1); S=S0; e0=E[:,0]*WV.sqrt(); lf=torch.where(w1.t0==0,ar,ar-1); q,v=S['qp'][lf].clone(),S['qv'][lf].clone(); q[0]=Q[0,0]; v[0]=0.; A=M(ctx(o1,Q,U,w1.mw,w1.t0,q,v))[:,IX]; g_=torch.Generator(device=D).manual_seed(100+ci); sc=e0.norm(dim=1)
    J0=e0.square().sum(1); xs_=-torch.linalg.solve(A@A.transpose(1,2)+1e-3*torch.eye(140,device=D),A@e0[:,:,None])[:,:,0]
    for nm in ('present','present/2','matched','step'):
        sim=[];lin=[]
        for b in range(1 if nm=='step' else (K+NB-1)//NB):
            if nm=='step': x=xs_[:,None]*torch.linspace(0,2,NB,device=D)[None,:,None]
            else: r=torch.randn(W,NB,140,device=D,generator=g_); x=r if nm=='present' else .5*r if nm=='present/2' else (r@Rt.T)*sc[:,None,None]
            z=torch.cat((torch.zeros(W,NB,35,device=D),x),2).view(W,NB,w1.k,35); w.S=sub(S0,ar.repeat_interleave(NB)); _,E=runx(w,U,rotxy(z,w1.h,True)*SC_); sim.append((E*WV.sqrt()).square().sum(2)); lin.append((e0[:,None]+x@A).square().sum(2))
        sim,lin=torch.cat(sim,1)[:,:K],torch.cat(lin,1)[:,:K]
        if nm=='step': R.setdefault(nm,[]).append((J0,sim,lin)); continue
        R.setdefault(nm,[]).append((J0,bon(torch.minimum(sim,sim),Ns),bon(lin,Ns)))
    print(ci,f's {time.time()-t0:.0f}',flush=True)
    if ci in (m//2-1,m-1):
        print('mean cost cm^2, start',round(float(torch.cat([a[0] for a in R['step']]).mean())*1e4,1)); print('best of N   '+' '.join(f'{n:6d}' for n in Ns))
        for nm in ('present','present/2','matched'):
            for t_,j in (('simulator',1),('response model',2)): print(f'  {nm:10s} {t_:15s}'+' '.join(f'{x:6.1f}' for x in (torch.cat([a[j] for a in R[nm]]).mean(0)*1e4).tolist()))
        s_=torch.cat([a[1] for a in R['step']]).mean(0)*1e4; l_=torch.cat([a[2] for a in R['step']]).mean(0)*1e4; ii=[0,NB//8,NB//4,3*NB//8,NB//2,3*NB//4,NB-1]; print('  step along the correction, length 0..2: simulator',' '.join(f'{s_[i]:.1f}' for i in ii),'| model',' '.join(f'{l_[i]:.1f}' for i in ii),'| best length per window',round(float(torch.cat([a[1] for a in R['step']]).min(1).values.mean())*1e4,1),flush=True)
        torch.save(dict(R={k:[tuple(y.cpu() for y in x) for x in v] for k,v in R.items()},Ns=Ns),out)
print('JOB_OK')
