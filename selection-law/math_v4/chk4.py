"""Random search for violations of the inequalities used in theorem_v4 and the size of ln N* - I - ln(1+lambda)."""
import sys, numpy as np
sys.path.insert(0,'../math')
from law import tilt, solve_beta, exact
seed=int(sys.argv[1]); r=np.random.default_rng(seed); W=dict(k3=0,lo=9,hi=-9,dlo=9,dhi=-9,l2I=0); gap=[]
def k3(b,u2,v): q=1+2*b*v; return (8*(v/q)**3+24*u2*v**2/q**4).sum()
def inst(kmax,cond):
    k=int(r.integers(1,kmax+1)); v=10**r.uniform(-cond,0,k); u2=10**r.uniform(-cond-2,2,k)*(r.random(k)<r.uniform(.2,1)); return u2,v
for _ in range(20000):
    u2,v=inst(60,r.uniform(0,8)); b1,b2=np.sort(10**r.uniform(-6,10,2))
    st=[]
    for b in(b1,b2):
        y,s2,lZ=tilt(b,u2,v); I=-b*y-lZ; st.append((y,s2,I,b*b*s2)); W['k3']=max(W['k3'],b*k3(b,u2,v)/(3*s2)); 
        if I>1e-9: W['l2I']=max(W['l2I'],b*b*s2/(2*I))
    dI=st[1][2]-st[0][2]
    if dI>1e-6*(1+st[1][2]): e=(st[1][3]-st[0][3])/dI; W['dlo']=min(W['dlo'],e); W['dhi']=max(W['dhi'],e)
print('kappa3 b/(3 s2) max %.4f (<=1); d lambda^2/dI range [%.4f,%.4f] (in [-1,2]); lambda^2/(2I) max %.4f (<=1)'%(W['k3'],W['dlo'],W['dhi'],W['l2I']))
import time; T=time.time(); n=0
while time.time()-T<40:
    u2,v=inst(40,r.uniform(0,6)); t=(u2.sum()+v.sum())*10**r.uniform(-4,-.01); b=solve_beta(t,u2,v)
    y,s2,lZ=tilt(b,u2,v); I=-b*t-lZ; lam=b*np.sqrt(s2)
    if not .5<I<250: continue
    try: x=exact(t,u2,v)
    except Exception as e: continue
    if np.isfinite(x): gap.append((x-I-np.log1p(lam),lam,I,len(v),x)); n+=1
g=np.array(gap); print('n',n,'ln N* - I - ln(1+lambda): min %.3f max %.3f nats'%(g[:,0].min(),g[:,0].max())); np.save(f'chk4_{seed}.npy',g)
