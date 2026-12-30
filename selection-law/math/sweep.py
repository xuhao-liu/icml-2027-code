"""sweep.py SEED PART NPARTS OUT [test]: exact counts against predictions over spectra, alignments, targets and scales"""
import sys,numpy as np,csv; from law import *
seed,part,np_,out=int(sys.argv[1]),int(sys.argv[2]),int(sys.argv[3]),sys.argv[4]; test=len(sys.argv)>5; L2=np.log(2)
def spectrum(f,k,r):
    i=np.arange(1,k+1.)
    p={'flat':np.ones(k),'cond10':10**(-r.uniform(0,1,k)),'cond1e3':10**(-r.uniform(0,3,k)),'cond1e5':10**(-r.uniform(0,5,k)),'power1':1/i,'power2':1/i**2,
       'lowrank1e-2':np.where(i<=max(1,k//8),1,1e-2),'lowrank1e-4':np.where(i<=max(1,k//8),1,1e-4),
       'exp':np.exp(-6*(i-1)/k),'twolevel':np.where(i<=k/2,1,1/30.),'wishart':np.linalg.eigvalsh((lambda X:X@X.T/(2*k))(r.standard_normal((k,2*k)))),'power1.5':i**-1.5}[f]
    return np.sort(np.maximum(p,1e-9))[::-1]/p.sum()
def align(a,p,r):
    k=len(p); g=r.standard_normal(k)**2; w={'random':1.,'top':(np.arange(k)<max(1,k//8))+1e-3,'bottom':(np.arange(k)>=k-max(1,k//8))+1e-3,'matched':p,'inverse':1/p,'sqrt':p**.5,'single':(np.arange(k)==k//2)+1e-4}[a]
    u2=g*w; return u2/u2.sum()
FA=['flat','cond10','cond1e3','cond1e5','power1','power2','lowrank1e-2','lowrank1e-4'] if not test else ['exp','twolevel','wishart','power1.5','cond1e3']
AL=['random','top','bottom','matched','inverse'] if not test else ['random','sqrt','single','top','bottom']
KS=[2,8,32,128] if not test else [3,12,48,100]; ET=[.8,.5,.2,.05] if not test else [.7,.35,.1]; SC=[1/16,1/4,1,4,16] if not test else [1/8,.5,2,8]
r=np.random.default_rng(seed); W=csv.writer(open(out,'w',buffering=1)); n=0
for k in KS:
  for f in FA:
    for a in AL:
      p=spectrum(f,k,r); u2=align(a,p,r)
      for eta in ET:
        w=brentq(lambda lw:(u2/(1+np.exp(lw)*p)).sum()-eta,-20,60); w=np.exp(w); s2=(w*p*u2/(1+w*p)**2).sum()/(p/(1+w*p)).sum()
        for c in SC:
          n+=1
          if n%np_!=part: continue
          v=c*s2*p; I,b,var=rate(eta,u2,v)
          try: ex=exact(eta,u2,v,**(dict(g=(400,180),n=201) if test else {}))/L2 if I<600 else np.nan
          except Exception as e: ex=np.nan
          W.writerow([k,f,a,eta,c,ex]+[g(eta,u2,v)/L2 for g in(bound,refined,gauss,linear,dim)]+[b*np.sqrt(var),p.max()/p.min(),(v.sum()**2/(v**2).sum())])
