"""run3.py PART NPARTS DIM INST0 NINST OUT: one quadratic fitted to m=4q isotropic evaluations per scale; it forecasts four other strategies that were never sampled; truth from 2^18 others."""
import sys,numpy as np,ioh
from math import lgamma; from scipy.special import log_ndtr,gammaln; from scipy.stats import genpareto
part,np_,n,i0,ni=map(int,sys.argv[1:6]); out=open(sys.argv[6],'w',buffering=1); J=[4,7,10,14,17]; q=(n+1)*(n+2)//2; m=4*q; M=2**18; G=.5772156649015329
def emin(c,J):
    c=np.sort(c); L=len(c); o=[]
    for j in J:
        N=2**j
        if N>L//2: o.append(np.nan); continue
        K=min(L-N+1,int(60*L/N)+1); i=np.arange(K); lw=gammaln(L-i)-gammaln(L-i-N+1)-gammaln(L+1)+gammaln(L-N+1)+np.log(N); o.append((np.exp(lw)*c[:K]).sum())
    return np.array(o)
_x=np.linspace(-9,14,40001); EM=np.array([np.trapezoid((_x>0)-np.exp(2**j*np.log(np.maximum(1-np.exp(log_ndtr(-_x)),1e-300))),_x) for j in J])
iu=np.triu_indices(n)
def feat(z): return np.concatenate([np.ones((len(z),1)),z,z[:,iu[0]]*z[:,iu[1]]],1)
def law(c0,g,h):                      # refined formula for c0+g.z+z'hz/2, no simulation, no fitted number
    bm=(1-1e-6)/-h.min() if h.min()<0 else np.inf; sc=1/np.sqrt((g**2).sum()+.5*(h**2).sum()); B=np.exp(np.linspace(np.log(sc*1e-3),np.log(min(bm,sc*1e7)),6000))[:,None]
    Q=1+B*h; t=c0+(.5*h/Q-B*g**2/Q+.5*B**2*g**2*h/Q**2).sum(1); s=np.sqrt((.5*(h/Q)**2+g**2/Q**3).sum(1)); b=B[:,0]; I=-b*t+b*c0+.5*np.log(Q).sum(1)-.5*b*b*(g**2/Q).sum(1)
    I=np.maximum(I,0); x=I+1.
    for _ in range(50): x=np.where(I>0,x-(x-1+np.exp(-x)-I)/np.maximum(1-np.exp(-x),1e-9),0)
    l=b*s; lN=np.maximum.accumulate(np.maximum(x,I-l*l/2-log_ndtr(-l)-G)); return np.interp(np.array(J)*np.log(2),lN,t)
def gpd(y):                           # extreme-value extrapolation from the lowest 20%
    y=np.sort(y); u=y[len(y)//5]; e=u-y[:len(y)//5]; k,_,s=genpareto.fit(e,floc=0); k=min(k,.45); N=2.**np.array(J)*.2; return u-(s/k*(N**k*np.exp(lgamma(1-k))-1) if abs(k)>1e-6 else s*(np.log(N)+G))
def gm(c0,g,h): return c0+.5*h.sum()-np.sqrt((g**2).sum()+.5*(h**2).sum())*EM      # same model, only mean and variance
def li(c0,g,h): return c0+.5*h.sum()-np.sqrt((g**2).sum())*EM                         # same model, only mean and slope
for fid in range(1,25):
  if fid%np_!=part: continue
  for ins in range(i0,i0+ni):
    P=ioh.get_problem(fid,instance=ins,dimension=n,problem_class=ioh.ProblemClass.BBOB); r=np.random.default_rng([fid,ins,n,3]); x0=r.uniform(-4,4,n); f=lambda X:np.asarray(P(X.tolist()))-P.optimum.y
    f0=f(x0[None])[0]; k=max(2,n//4); w=10**np.linspace(0,-2,n); w/=w.mean()
    for sg in(.1,.3,1.,3.):
        Z=r.standard_normal((m,n)); yt=f(x0+sg*Z); F=feat(Z); c=np.linalg.lstsq(F,yt,rcond=None)[0]; r2=1-((yt-F@c)**2).sum()/(m-q)/yt.var()
        H=np.zeros((n,n)); H[iu]=c[n+1:]; H=H+H.T; h,V=np.linalg.eigh(H); g=V.T@c[1:n+1]; hz=np.maximum(np.abs(h),1e-3*np.abs(h).max()); z=-(g/hz); z*=min(1,1.5*np.sqrt(n)/np.linalg.norm(z)); step=V@z; nw=f((x0+sg*step)[None])[0]
        Q=np.linalg.qr(np.concatenate([step[:,None],r.standard_normal((n,n-1))],1))[0]; R=np.linalg.qr(r.standard_normal((n,n)))[0]
        S={'iso':np.eye(n),'toward':Q*np.sqrt(w),'random':R*np.sqrt(w),'away':Q[:,::-1]*np.sqrt(w),'subspace':np.concatenate([R[:,:k]*np.sqrt(n/k),np.zeros((n,n-k))],1)}   # equal energy; toward, random, away share the spectrum
        for sn,A in S.items():
            hh,VV=np.linalg.eigh(A.T@H@A); gg=VV.T@(A.T@c[1:n+1]); own=f(x0+sg*r.standard_normal((m,n))@A.T)
            pr=[law(c[0],gg,hh),gm(c[0],gg,hh),li(c[0],gg,hh),gpd(own)]
            T=np.concatenate([f(x0+sg*r.standard_normal((2**16,n))@A.T) for _ in range(4)]); mean=T.mean(); T=emin(T,J)
            print(fid,ins,n,sn,sg,*['%.8g'%x for x in(f0,r2,mean,yt.min(),nw,own.min(),*T,*[x for p in pr for x in p])],sep=',',file=out)
