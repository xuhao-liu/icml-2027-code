# recompute the truth of the frozen controlled-math test (math/t*.csv, read only) with the grid of exact2.py
import sys, csv, numpy as np; sys.path.insert(0,'../math')
from exact2 import *; from law import rate
sys.argv=['x','20261229','0','1','/dev/null','test']; src=open('../math/sweep.py').read(); part=int(__import__('os').environ['PART'])
old={}
for f in range(5):
    for q in csv.reader(open(f'../math/t{f}.csv')): old[(q[0],q[1],q[2],q[3],q[4])]=float(q[5])
pre=src.split("r=np.random.default_rng(seed)")[0]; exec(pre); part=int(__import__('os').environ['PART']); r=np.random.default_rng(seed); n=0; out=[]
for k in KS:
  for f in FA:
    for a in AL:
      p=spectrum(f,k,r); u2=align(a,p,r)
      for eta in ET:
        w=np.exp(brentq(lambda lw:(u2/(1+np.exp(lw)*p)).sum()-eta,-20,60)); s2=(w*p*u2/(1+w*p)**2).sum()/(p/(1+w*p)).sum()
        for c in SC:
          n+=1; o=old.get((str(k),f,a,str(eta),str(c)),np.nan)
          if n%4!=part or not 1<=o<=400 : continue
          v=c*s2*p; I,b,var=rate(eta,u2,v); x=exact2(eta,u2,v,.15,121)/np.log(2); out.append((x,o,I/np.log(2),b*np.sqrt(var),b*eta))
np.save(f'refrozen_{part}.npy',np.array(out))
