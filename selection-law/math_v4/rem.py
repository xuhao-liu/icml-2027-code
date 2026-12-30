# remainder of the refined formula: (ln N* - [I - lam^2/2 - ln Phi(-lam) - gamma]) * (1+lam^2) should stay bounded; also F(t) itself
import sys, time, numpy as np
from exact2 import *
from scipy.special import log_ndtr
seed=int(sys.argv[1]); r=np.random.default_rng(200+seed); T=time.time(); G=[]
while time.time()-T<25:
    k=int(10**r.uniform(0,2.6)); c=r.uniform(0,5); v=10**r.uniform(-c,0,k); u2=10**r.uniform(-c-2,3,k)*(r.random(k)<r.uniform(.05,1)); t=(u2.sum()+v.sum())*10**r.uniform(-3,-.02)
    b=solve_beta(t,u2,v); y,s2,lZ=tilt(b,u2,v); I=-b*t-lZ; l=b*np.sqrt(s2)
    if not .5<I<600 : continue
    sp=I-l*l/2-log_ndtr(-l); lF=float(lnF(np.array([t]),u2,v,401)[0]); x=exact2(t,u2,v,.1,161)
    G.append((l,(x-sp+.5772156649)*(1+l*l),(lF+sp)*(1+l*l),k,I,x-exact2(t,u2,v,.05,241) if len(G)%6==0 else 0))
np.save(f'rem_{seed}.npy',np.array(G))
