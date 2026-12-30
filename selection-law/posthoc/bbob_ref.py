"""bbob_ref.py PART NPARTS DIM INST0 NINST OUT : after the test. Repeats bbob/run3.py with the same fits and draws the reference a second time from an independent stream, to measure how repeatable the reference gains are. Also the three-moment forecast (shifted gamma with the mean, variance and third cumulant of the fitted quadratic)."""
import sys,os
P=os.path.dirname(os.path.abspath(__file__)); s=open(P+'/../bbob/run3.py').read()
def r(a,b):
    global s
    assert s.count(a)==1,a; s=s.replace(a,b)
r("mean=T.mean(); T=emin(T,J)","mean=T.mean(); T=emin(T,J); rr=np.random.default_rng([fid,ins,n,int(sg*10),['iso','toward','random','away','subspace'].index(sn),99]); T2=np.concatenate([f(x0+sg*rr.standard_normal((2**16,n))@A.T) for _ in range(4)]); mean2=T2.mean(); T2=emin(T2,J)")
r("(f0,r2,mean,yt.min(),nw,own.min(),*T,*[x for p in pr for x in p])","(r2,mean,*T,mean2,*T2,*pr[0],*pr[1])")
r("for fid in range(1,25):",'''from scipy.stats import pearson3
_w=np.geomspace(1e-9,60,700); _ew=np.exp(-_w)
def tm(c0,g,h):
    s2=(g**2).sum()+.5*(h**2).sum(); k3=(h**3+3*g**2*h).sum(); sk=np.clip(k3/s2**1.5,-2.8284,2.8284); o=[]
    for j in J: q=pearson3.ppf(-np.expm1(-_w/2**j),sk if abs(sk)>1e-6 else 0); q=np.maximum(q,-1e6); o.append(np.trapezoid(q*_ew,_w)+q[0]*_w[0])
    return c0+.5*h.sum()+np.sqrt(s2)*np.array(o)
for fid in range(1,25):''')
r("pr=[law(c[0],gg,hh),","pr=[law(c[0],gg,hh),tm(c[0],gg,hh),")
exec(compile(s,'bbob_ref','exec'))
