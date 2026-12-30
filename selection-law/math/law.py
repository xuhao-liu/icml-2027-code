"""Best-of-N for D = sum (u_i + sqrt(v_i) z_i)^2, v = sigma^2 p. All counts are natural logs of N.
exact(): contour integral for the distribution of D, then E min_N by quadrature. The rest are predictions."""
import numpy as np
from scipy.special import log_ndtr
from scipy.optimize import brentq
G=0.5772156649015329
def tilt(b,u2,v):
    q=1+2*b*v; return (u2/q**2+v/q).sum(), (2*(v/q)**2+4*u2*v/q**3).sum(), -.5*np.log(q).sum()-b*(u2/q).sum()   # mean, variance, ln Z
def solve_beta(t,u2,v):
    f=lambda lb:tilt(np.exp(lb),u2,v)[0]-t
    if u2.sum()+v.sum()<=t: return None
    hi=0.; 
    while f(hi)>0: hi+=3
    lo=hi-3
    while f(lo)<0: lo-=3
    return np.exp(brentq(f,lo,hi,xtol=1e-12))
def lnN_from_rate(I): # ln N - 1 + 1/N = I
    return brentq(lambda x:x-1+np.exp(-x)-I,0,I+2) if I>0 else 0.
def rate(t,u2,v): b=solve_beta(t,u2,v); return (0.,0.,1.) if b is None else (-b*t-tilt(b,u2,v)[2],b,tilt(b,u2,v)[1])
def bound(t,u2,v): return lnN_from_rate(rate(t,u2,v)[0])
def refined(t,u2,v):          # saddle point for P(D<=t), Gumbel mean for the minimum; no fitted number
    I,b,s2=rate(t,u2,v)
    if I<=0: return 0.
    l=b*np.sqrt(s2); return max(lnN_from_rate(I),I-l*l/2-log_ndtr(-l)-G)
_x=np.linspace(-9,45,6000); _lt=log_ndtr(-_x)
_lN=np.concatenate([np.linspace(0,30,301),np.linspace(30.5,900,1500)])
def _emax(lN): # E max of N normals
    lc=np.where(_x<-5,np.log1p(-np.exp(log_ndtr(_x))),_lt); a=np.exp(np.minimum(lN+np.log(-log_ndtr(_x)),50)); c=np.exp(-a)  # P(max<=x)
    return _x[-1]-np.trapezoid(c,_x)
_E=np.array([_emax(l) for l in _lN]); _E[0]=0
def ev(m): return float(np.interp(m,_E,_lN)) if m<_E[-1] else np.inf
def gauss(t,u2,v): return ev(max(0,(u2.sum()+v.sum()-t)/np.sqrt((2*v**2+4*u2*v).sum())))   # mean and variance only
def linear(t,u2,v): return ev(max(0,(u2.sum()+v.sum()-t)/np.sqrt((4*u2*v).sum()+1e-300)))    # gradient only (mean known)
def dim(t,u2,v): return lnN_from_rate(max(0,.5*len(v)*np.log(u2.sum()/t)))                    # k and target only
def lnF(y,u2,v,n=111):
    y=np.asarray(y,float); m=lambda s:(u2/(1+2*s[:,None]*v)**2+v/(1+2*s[:,None]*v)).sum(1)
    lo,hi=np.full(len(y),-60.),np.full(len(y),80.)       # ln c, saddle of s y + ln M(-s) - ln s
    lo-=np.log(v.max()); hi-=np.log(v.max())
    for _ in range(60):
        mid=(lo+hi)/2; s=np.exp(mid); neg=y-m(s)-1/s<0; lo=np.where(neg,mid,lo); hi=np.where(neg,hi,mid)
    c=np.exp((lo+hi)/2); q=1+2*c[:,None]*v; k2=(2*(v/q)**2+4*u2*v/q**3).sum(1)+1/c**2
    h=1/np.sqrt(k2); a=((8*(v/q)**3+24*u2*v**2/q**4).sum(1)+2/c**3)/(8*k2); wm=np.sqrt(55/(a*y)); L=np.arcsinh(wm/h); xi=np.linspace(0,1,n)*L[:,None]; w=h[:,None]*np.sinh(xi); dw=h[:,None]*np.cosh(xi)*(L/(n-1))[:,None]
    s=c[:,None]+1j*w-a[:,None]*w*w; ds=1j-2*a[:,None]*w; e=s*y[:,None]-np.log(s)
    for ui,vi in zip(u2,v): qq=1+2*s*vi; e-=.5*np.log(qq)+s*ui/qq
    e0=e[:,0].real; f=np.exp(e-e0[:,None])*ds/1j; f[:,0]*=.5
    return np.minimum(e0+np.log(np.maximum((f*dw).real.sum(1)/np.pi,1e-300)),0)
def exact(t,u2,v,ret=False,g=(170,80),n=111):
    b=solve_beta(t,u2,v); 
    if b is None: return 0.
    ED=u2.sum()+v.sum(); sd=np.sqrt((2*v**2+4*u2*v).sum()); top=ED+14*sd+20*v.max(); y1=min(t+45/b,top)
    y=np.unique(np.concatenate([np.linspace(y1/2000,y1,g[0]),np.linspace(y1,top,g[1])])); lf=lnF(y,u2,v,n); lf=np.maximum.accumulate(lf)
    l1=np.log(np.maximum(-np.log1p(-np.minimum(np.exp(lf),1-1e-15)),1e-320)); l1=np.where(lf<-30,lf,l1)
    def em(lN): g=np.exp(-np.exp(np.minimum(lN+l1,50))); return y[0]+np.trapezoid(g,y)
    if ret: return em
    hi=2.
    while em(hi)>t: hi*=1.6
    return brentq(lambda x:em(x)-t,0,hi,xtol=1e-7) if em(0)>t else 0.
