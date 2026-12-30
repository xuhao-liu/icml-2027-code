"""run.py MODE PART NPARTS : linear inverse problems on real images, best-of-N draws from a Gaussian prior, cost = data misfit |A x - y|^2.
MODE design = data and operators of pilot.py (code check only). MODE smoke = synthetic noise images with the test operators (crash and timing check). MODE test = data sets and operators never used before.
Target = misfit after one prior-preconditioned gradient step taken at a fraction w of the exact line-search step.
Everything on the right of the forecast is computed from A, the prior and y, never from the true image."""
import sys, os, numpy as np, warnings; warnings.filterwarnings('ignore')
H=os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0,H+'/../math'); sys.path.insert(0,H+'/../math_v4')
from law import refined, bound, gauss, linear, dim, rate
from exact2 import exact2
from scipy.special import gammaln
from scipy.stats import genpareto
from math import lgamma
mode,part,npart=sys.argv[1],int(sys.argv[2]),int(sys.argv[3]); SEED={'design':7,'smoke':5,'test':20261230}[mode]
FR=(.05,.1,.2,.4,.7,1.); SC=(.03,.1,.3,1.); NOISE=(.02,.1); NIM=12; CH=2**16; NCH={'design':8,'smoke':1,'test':32}[mode]; L2=np.log(2)
def images():
    r=np.random.default_rng(SEED)
    if mode=='design':
        from sklearn.datasets import load_digits; d=load_digits().data/16.; r.shuffle(d); return {'digits':(d[:1200],d[1200:],8)}
    if mode=='smoke': a=np.cumsum(r.standard_normal((3000,784)),1)/28; return {'noise':(a[:2000],a[2000:],28)}
    z=np.load(H+'/data/images.npz'); return {d:(z[d+'_train'].astype(float),z[d+'_test'].astype(float),28) for d in('fashion','cifar','organ')}
def operators(n):
    r=np.random.default_rng(SEED+1); I=np.eye(n*n).reshape(-1,n,n)
    if mode=='design':
        from scipy.ndimage import gaussian_filter; return {'blur':np.array([gaussian_filter(e,1.).ravel() for e in I]).T,'mask':np.eye(n*n)[r.permutation(n*n)[:n*n//2]]}
    from scipy.ndimage import uniform_filter1d
    c=np.sort(np.concatenate([[0],1+r.permutation(n//2)[:n//4]])); F=np.fft.fft2(I,axes=(1,2),norm='ortho')[:,:,c].reshape(n*n,-1).T
    return {'motion':np.array([uniform_filter1d(e,7,axis=1,mode='nearest').ravel() for e in I]).T,'pool4':np.array([e.reshape(n//4,4,n//4,4).mean((1,3)).ravel() for e in I]).T,
            'fourier':np.concatenate([F.real,F.imag]),'gaussian':r.standard_normal((64,n*n))/8}
def priors(tr,n):
    C=np.cov(tr.T); g=np.stack(np.meshgrid(range(n),range(n),indexing='ij'),-1).reshape(-1,2); d=np.sqrt(((g[:,None]-g[None])**2).sum(-1))/(n/8)
    return {'white':np.eye(n*n)/n/n,'matern':(1+np.sqrt(3)*d)*np.exp(-np.sqrt(3)*d)/n/n,'data':C/np.trace(C)}
gN=np.arange(0,15.01,.25); W=np.zeros((len(gN),CH)); 
for a,g in enumerate(gN):              # E min of N draws without replacement from CH sorted draws
    N=2**g; i=np.arange(CH-int(np.ceil(N))+1); w=np.exp(np.log(N)+gammaln(CH-i)-gammaln(CH-i-N+1)-gammaln(CH+1)+gammaln(CH-N+1)); W[a,i]=w/w.sum()
W=W.astype(np.float32); out=open(f'{H}/{mode}_{part}.csv','w',buffering=1)
if part==0: print('data,op,prior,image,noise,scale,frac,log2N,se,law,bound,gauss,slope,dim,integral,gpd1024,k,lam,rank_floor',file=open(f'{H}/{mode}_header.csv','w'))
def gpd(y):   # reference only: extreme-value fit to 1,024 misfits already drawn from this proposal; returns the forecast curve on gX
    y=np.sort(y); u=y[len(y)//5]; e=u-y[:len(y)//5]; k,_,s=genpareto.fit(e,floc=0); k=min(k,.45); N=2.**gX*.2
    return u-(s/k*(N**k*np.exp(lgamma(1-k))-1) if abs(k)>1e-6 else s*(np.log(N)+.5772156649))
gX=np.arange(2.5,60.1,.25); j=-1
for dn,(tr,te,n) in images().items():
    ops=operators(n); mu=tr.mean(0); E=((tr-mu)**2).sum(1).mean(); K=priors(tr,n); im=te[np.random.default_rng(SEED+2).permutation(len(te))[:NIM]]
    for on,A in ops.items():
        for cn,S in K.items():
            j+=1
            if j%npart!=part: continue
            r=np.random.default_rng([SEED,j]); w,V=np.linalg.eigh(A@S@A.T*E); keep=w>1e-7*w.max(); w,V=w[keep],V[:,keep]; k=len(w); J=[]
            sig=np.sqrt((((im-mu)@A.T)**2).mean())
            for ii,x in enumerate(im):
                for nz in NOISE:
                    e=A@mu-(A@x+nz*sig*r.standard_normal(len(A))); u=V.T@e; rest=max(0.,(e@e)-(u@u)); a=(w*u*u).sum()/(w*w*u*u).sum(); gain=(w*u*u).sum()*a   # exact line search along w*u
                    for s in SC: J.append((ii,nz,s,u,rest,gain))
            U=np.array([q[3] for q in J]); s=np.array([q[2] for q in J]); T=np.zeros((NCH,len(J),len(gN))); sw=np.sqrt(w)
            X1=(2*U*sw*np.sqrt(s)[:,None]).T.astype(np.float32); X2=(w[None]*s[:,None]).T.astype(np.float32); c0=(U*U).sum(1)
            for b in range(NCH):
                Z=r.standard_normal((CH,k),dtype=np.float32); D=Z@X1; Z*=Z; D+=Z@X2; D=D.T
                if b==0: Y=D[:,:1024]+c0[:,None]
                D=D.copy(); D.sort(axis=1); T[b]=(D@W.T)+c0[:,None]
            m=T.mean(0); se=T.std(0,ddof=1)/np.sqrt(NCH)
            for q,(ii,nz,s_,u,rest,gain) in enumerate(J):
                v=s_*w; u2=u*u; gc=gpd(Y[q])
                for f in FR:
                    t=(u2.sum())-(2*f-f*f)*gain      # misfit inside the range of A S A^T; the unreachable part 'rest' is a constant
                    if not m[q,-1]<t<m[q,0]: continue
                    x=np.interp(-t,-m[q],gN); i=min(int(x/.25),len(gN)-2); sl=(m[q,i]-m[q,i+1])/.25; e1=np.interp(x,gN,se[q])/sl
                    I,b_,s2=rate(t,u2,v); it=exact2(t,u2,v)/L2 if q%24==0 and k<=100 else np.nan; gp=np.interp(-t,-gc,gX)
                    print(dn,on,cn,ii,nz,s_,f,*['%.4f'%z for z in(x,e1,*[g(t,u2,v)/L2 for g in(refined,bound,gauss,linear,dim)],it,gp)],k,'%.3f'%(b_*np.sqrt(s2)),'%.3f'%(rest/(rest+u2.sum())),sep=',',file=out)
            print(dn,on,cn,'k',k,flush=True)
