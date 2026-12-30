"""qg.py MODE PART NPARTS : after the tests. Extra comparison: the single-step quality gain of evolution strategies (Akimoto, Auger, Hansen 2018, eq. 17 with one parent), solved for N.
Cost along the gradient direction is quadratic, all other directions are averaged: E min = E D + g E[x] + h/2 (E[x^2]-1), x = lowest of N standard normals, g = 2 sqrt(sum u2 v), h = 2 sum u2 v^2 / sum u2 v. MODE inverse or math."""
import sys,os,csv,numpy as np
from scipy.special import log_ndtr
P=os.path.dirname(os.path.abspath(__file__)); mode,part,npart=sys.argv[1],int(sys.argv[2]),int(sys.argv[3]); sys.path[:0]=[P+'/../math',P+'/../math_v4']; L2=np.log(2)
x=np.linspace(-40,12,60001); lc=log_ndtr(x); lN=np.linspace(0,400,1601)*L2; E1=np.zeros(len(lN)); E2=E1.copy()   # law of the lowest of N: P(min<=x)=1-(1-Phi)^N
for i,l in enumerate(lN):
    a=np.exp(np.minimum(l+np.where(lc<-30,lc,np.log(np.maximum(-np.log1p(-np.exp(np.minimum(lc,-1e-16))),1e-300))),50)); S=np.exp(-a); d=-np.diff(S); m=.5*(x[1:]+x[:-1]); E1[i]=(d*m).sum(); E2[i]=(d*m*m).sum()
def qg(t,u2,v):
    a=(u2*v).sum(); g=2*np.sqrt(a); h=2*(u2*v*v).sum()/max(a,1e-300); y=np.minimum.accumulate(u2.sum()+v.sum()+g*E1+.5*h*(E2-1)); return np.interp(-t,-y,lN)/L2 if y[-1]<=t else np.inf
from scipy.stats import gamma as Ga
def p3(t,u2,v):   # Pearson's three-moment approximation: D is replaced by a shifted gamma variable with the same mean, variance and third cumulant
    m=(u2+v).sum(); s2=(2*v*v+4*u2*v).sum(); k3=8*(v**3+3*u2*v*v).sum(); sh=4*s2**3/k3**2; th=k3/(2*s2); z=t-(m-sh*th)
    if z<=0: return np.inf
    if t>=m: return 0.
    lo=Ga.logcdf(z/th,sh); b=max(np.exp(Ga.logpdf(z/th,sh)-lo)/th,1e-300); y=np.unique(np.concatenate([[0.],np.geomspace(z*1e-6,z,60),np.maximum(z-np.arange(0,60,.1)/b,0),z+np.arange(0,60,.1)/b,np.geomspace(z,z+60/b+14*np.sqrt(s2)+40*th,400)])); lf=Ga.logcdf(y/th,sh); l1=np.where(lf<-30,lf,np.log(np.maximum(-np.log1p(-np.exp(np.minimum(lf,-1e-16))),1e-300)))
    em=lambda l:np.trapezoid(np.exp(-np.exp(np.minimum(l+l1,50))),y)-z; hi=max(2.,-lo+3)
    while em(hi)>0 and hi<3000: hi*=1.5
    from scipy.optimize import brentq
    return brentq(em,0,hi,xtol=1e-7)/L2 if em(0)>0 and em(hi)<=0 else (0. if em(0)<=0 else np.inf)
if __name__=='__main__' and mode=='inverse':
    I0=P+'/../inverse'; src=open(I0+'/run.py').read(); a=src.index('def images'); b=src.index('gN=np.arange'); SEED=20261230; H=I0; mode='test'; FR=(.05,.1,.2,.4,.7,1.); SC=(.03,.1,.3,1.); NOISE=(.02,.1); NIM=12; exec(src[a:b])
    seen={tuple(r[:4])+tuple(float(z) for z in r[4:7]):r for i in range(6) for r in csv.reader(open(f'{I0}/test_{i}.csv')) if 6<=float(r[7])<=15}; j=-1; O=[]
    for dn,(tr,te,n) in images().items():
        ops=operators(n); mu=tr.mean(0); E=((tr-mu)**2).sum(1).mean(); K=priors(tr,n); im=te[np.random.default_rng(SEED+2).permutation(len(te))[:NIM]]
        for on,A in ops.items():
            for cn,S in K.items():
                j+=1
                if j%npart!=part: continue
                r=np.random.default_rng([SEED,j]); w,V=np.linalg.eigh(A@S@A.T*E); keep=w>1e-7*w.max(); w,V=w[keep],V[:,keep]; sig=np.sqrt((((im-mu)@A.T)**2).mean())
                for ii,z in enumerate(im):
                    for nz in NOISE:
                        e=A@mu-(A@z+nz*sig*r.standard_normal(len(A))); u=V.T@e; a_=(w*u*u).sum()/(w*w*u*u).sum(); gain=(w*u*u).sum()*a_
                        for s in SC:
                            for f in FR:
                                q=seen.get((dn,on,cn,str(ii),nz,s,f))
                                if q is None: continue
                                u2=u*u; t=u2.sum()-(2*f-f*f)*gain; O.append((j,ii,nz,s,f,float(q[7]),float(q[9]),qg(t,u2,s*w),p3(t,u2,s*w)))
    np.save(f'{P}/x/qg_inv_{part}.npy',np.array(O).reshape(-1,9)); print(part,len(O))
elif __name__=='__main__':
    from law import *; from scipy.optimize import brentq
    old={tuple(q[:5]):q for f in range(5) for q in csv.reader(open(f'{P}/../math/t{f}.csv'))}; src=open(P+'/../math/sweep.py').read(); sys.argv=['x','20261229','0','1','/dev/null','test']; exec(src.split("r=np.random.default_rng(seed)")[0]); r=np.random.default_rng(seed); O=[]
    for k in KS:
        for f in FA:
            for a in AL:
                p=spectrum(f,k,r); u2=align(a,p,r)
                for eta in ET:
                    w=np.exp(brentq(lambda lw:(u2/(1+np.exp(lw)*p)).sum()-eta,-20,60)); s2=(w*p*u2/(1+w*p)**2).sum()/(p/(1+w*p)).sum()
                    for c in SC:
                        v=c*s2*p; key=[q for q in ((str(k),f,a,str(eta),str(c)),(f,str(k),a,str(eta),str(c)),(str(k),f,a,'%g'%eta,'%g'%c)) if q in old]
                        if not key: print('key?',list(old)[:2],(k,f,a,eta,c)); sys.exit()
                        q=old[key[0]]; O.append((k,eta,c,float(q[5]),float(q[7]),refined(eta,u2,v)/L2,qg(eta,u2,v),p3(eta,u2,v),hash(key[0][:2]+key[0][3:])%10**9))
    np.save(P+'/x/qg_math.npy',np.array(O)); print(len(O))
