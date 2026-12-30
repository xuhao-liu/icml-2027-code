"""ln N* with a grid in units of 1/beta around the target (math/law.py uses 170 points on [0, t+45/beta], too coarse when beta*t is large)."""
import sys, warnings, numpy as np; warnings.filterwarnings('ignore'); sys.path.insert(0,'../math')
from law import tilt, solve_beta, lnF
from scipy.optimize import brentq
def exact2(t,u2,v,step=.1,n=161):
    b=solve_beta(t,u2,v); ED=u2.sum()+v.sum(); sd=np.sqrt((2*v**2+4*u2*v).sum()); top=ED+14*sd+20*v.max()
    lo=max(t-60/b,t*1e-9); d=np.arange(0,60,step)/b
    y=np.concatenate([[lo],t-d[::-1],t+d[1:],t+60/b*np.geomspace(1.0001,max(1.001,(top-t)*b/60),250),np.geomspace(max(t*1e-9,1e-300),max(lo,t*2e-9),40)])
    y=np.unique(y[(y>0)&(y<=top)]); lf=np.maximum.accumulate(lnF(y,u2,v,n))
    l1=np.log(np.maximum(-np.log1p(-np.minimum(np.exp(lf),1-1e-15)),1e-320)); l1=np.where(lf<-30,lf,l1)
    em=lambda lN:y[0]+np.trapezoid(np.exp(-np.exp(np.minimum(lN+l1,50))),y)
    hi=2.
    while em(hi)>t: hi*=1.6
    return brentq(lambda x:em(x)-t,0,hi,xtol=1e-7) if em(0)>t else 0.
