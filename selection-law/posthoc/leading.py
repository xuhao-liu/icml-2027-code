"""After the test: leading error of formula (iii). A formal expansion gives ln N0 - [I - ln G(lam) - gamma] = c/lam^2 + o(1/lam^2), c = pi^2/12 - r3/2 + 5 r3^2/24 - r4/8, r3 = b k3/s^2, r4 = b^2 k4/s^2 (cumulants of D under the tilt).
pi^2/12 comes from the expected minimum, the rest from the lower tail. Checked on random problems and on the stored tests."""
import sys,os,time,csv,numpy as np
H=os.path.dirname(os.path.abspath(__file__)); sys.path[:0]=[H+'/../math',H+'/../math_v4']
from law import solve_beta,tilt,lnF; from exact2 import exact2; from scipy.special import log_ndtr
def coef(t,u2,v):
    b=solve_beta(t,u2,v); q=1+2*b*v; ta=v/q; a2=u2/q**2; s2=(2*ta**2+4*a2*ta).sum(); r3=b*(8*ta**3+24*a2*ta**2).sum()/s2; r4=b*b*(48*ta**4+192*a2*ta**3).sum()/s2; y,_,lZ=tilt(b,u2,v); l=b*np.sqrt(s2)
    tail=r3/2-5*r3**2/24+r4/8; return l,-b*t-lZ,tail,np.pi**2/12-tail,r3,r4
if __name__=='__main__':
    r=np.random.default_rng(77); T0=time.time(); G=[]
    while time.time()-T0<40:
        k=int(10**r.uniform(0,1.8)); c=r.uniform(0,4); v=10**r.uniform(-c,0,k); u2=10**r.uniform(-c-2,3,k)*(r.random(k)<r.uniform(.05,1)); t=(u2.sum()+v.sum())*10**r.uniform(-3,-.02); l,I,ta,co,r3,r4=coef(t,u2,v)
        if not(2<l<30 and I<600): continue
        sp=I-l*l/2-log_ndtr(-l); lF=float(lnF(np.array([t]),u2,v,401)[0]); x=exact2(t,u2,v,.05,241); G.append((l,(lF+sp)*l*l,ta,(x-sp+np.euler_gamma)*l*l,co,r3,r4))
    G=np.array(G); print('problems',len(G),'coefficient range',G[:,4].min().round(3),G[:,4].max().round(3))
    for a,b in((2,4),(4,8),(8,16),(16,30)):
        m=(G[:,0]>=a)&(G[:,0]<b); print('lambda %d-%d n=%d tail: median |scaled - predicted| %.3f max %.3f; count: %.3f max %.3f'%(a,b,m.sum(),*[f(np.abs(G[m,i]-G[m,i+1])) for i in(1,3) for f in(np.median,np.max)]))
