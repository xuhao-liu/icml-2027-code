"""censor.py PART NPARTS : after the test. Which settings never reached the target within 2^15 draws, and what did the law say about them? Rebuilds every setting of inverse/run.py without drawing samples."""
import sys,os,csv,numpy as np
H=os.path.dirname(os.path.abspath(__file__)); I0=H+'/../inverse'; part,npart=int(sys.argv[1]),int(sys.argv[2]); sys.path[:0]=[H+'/../math',H+'/../math_v4']
src=open(I0+'/run.py').read(); a=src.index('def images'); b=src.index('gN=np.arange'); from law import refined,bound,gauss,linear
SEED=20261230; mode='test'; H=I0; FR=(.05,.1,.2,.4,.7,1.); SC=(.03,.1,.3,1.); NOISE=(.02,.1); NIM=12; exec(src[a:b]); L2=np.log(2)
seen={tuple(r[:4])+tuple(float(x) for x in r[4:7]):float(r[7]) for i in range(6) for r in csv.reader(open(f'{I0}/test_{i}.csv'))}
j=-1; O=[]
for dn,(tr,te,n) in images().items():
    ops=operators(n); mu=tr.mean(0); E=((tr-mu)**2).sum(1).mean(); K=priors(tr,n); im=te[np.random.default_rng(SEED+2).permutation(len(te))[:NIM]]
    for on,A in ops.items():
        for cn,S in K.items():
            j+=1
            if j%npart!=part: continue
            r=np.random.default_rng([SEED,j]); w,V=np.linalg.eigh(A@S@A.T*E); keep=w>1e-7*w.max(); w,V=w[keep],V[:,keep]; sig=np.sqrt((((im-mu)@A.T)**2).mean())
            for ii,x in enumerate(im):
                for nz in NOISE:
                    e=A@mu-(A@x+nz*sig*r.standard_normal(len(A))); u=V.T@e; a_=(w*u*u).sum()/(w*w*u*u).sum(); gain=(w*u*u).sum()*a_
                    for s in SC:
                        for f in FR:
                            u2=u*u; v=s*w; t=u2.sum()-(2*f-f*f)*gain; T=seen.get((dn,on,cn,str(ii),nz,s,f),np.nan)
                            if t<=1e-9*u2.sum(): O.append((j,ii,nz,s,f,T,np.inf,np.inf,np.inf,np.inf,0)); continue   # equal spectrum: the full step reaches the optimum, no finite N does
                            if t>=u2.sum()+v.sum(): O.append((j,ii,nz,s,f,T,0,0,0,0,1)); continue
                            O.append((j,ii,nz,s,f,T,refined(t,u2,v)/L2,bound(t,u2,v)/L2,gauss(t,u2,v)/L2,linear(t,u2,v)/L2,0))
np.save(f'{os.path.dirname(os.path.abspath(__file__))}/censor_{part}.npy',np.array(O)); print(part,len(O))
