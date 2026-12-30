"""After the test: the usual inversion N = 1/P(D<=t) and the same with the Euler term, using the numerically exact P(D<=t), on the frozen controlled problems."""
import sys,os,csv,numpy as np
H=os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0,H+'/../math'); from law import *
old={tuple(q[:5]):float(q[5]) for f in range(5) for q in csv.reader(open(f'{H}/../math/t{f}.csv'))}
src=open(H+'/../math/sweep.py').read(); sys.argv=['x','20261229','0','1','/dev/null','test']; exec(src.split("r=np.random.default_rng(seed)")[0]); r=np.random.default_rng(seed); O=[]
for k in KS:
  for f in FA:
    for a in AL:
      p=spectrum(f,k,r); u2=align(a,p,r)
      for eta in ET:
        w=np.exp(brentq(lambda lw:(u2/(1+np.exp(lw)*p)).sum()-eta,-20,60)); s2=(w*p*u2/(1+w*p)**2).sum()/(p/(1+w*p)).sum()
        for c in SC:
          x=old[tuple(str(z) for z in(k,f,a,eta,c))]
          if 1<x<=400: O.append((x,-lnF(np.array([eta]),u2,c*s2*p,201)[0]/L2))
O=np.array(O)
for n,g in(('1/F',0),('1/F minus gamma',.5772156649/L2)): e=np.abs(O[:,1]-g-O[:,0]); print(n,len(O),'median %.3f 95%% %.3f max %.3f'%(np.median(e),np.quantile(e,.95),e.max()))
