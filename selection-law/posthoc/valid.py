"""valid.py PART NPARTS PER : after the test. Integral reference for a sample of the scored inverse settings, PER per combination of data, operator and prior, evenly spaced in the measured count, for every k. Also the exact ln P(D<=t)."""
import sys,os,csv,numpy as np
H=os.path.dirname(os.path.abspath(__file__)); I0=H+'/../inverse'; part,npart=int(sys.argv[1]),int(sys.argv[2]); sys.path[:0]=[H+'/../math',H+'/../math_v4']
src=open(I0+'/run.py').read(); a=src.index('def images'); b=src.index('gN=np.arange'); from law import refined,bound,gauss,linear,lnF; from exact2 import exact2; PER=int(sys.argv[3])
SEED=20261230; mode='test'; H=I0; FR=(.05,.1,.2,.4,.7,1.); SC=(.03,.1,.3,1.); NOISE=(.02,.1); NIM=12; exec(src[a:b]); L2=np.log(2)
seen={tuple(r[:4])+tuple(float(x) for x in r[4:7]):float(r[7]) for i in range(6) for r in csv.reader(open(f'{I0}/test_{i}.csv'))}
j=-1; O=[]
for dn,(tr,te,n) in images().items():
    ops=operators(n); mu=tr.mean(0); E=((tr-mu)**2).sum(1).mean(); K=priors(tr,n); im=te[np.random.default_rng(SEED+2).permutation(len(te))[:NIM]]
    for on,A in ops.items():
        for cn,S in K.items():
            j+=1
            if j%npart!=part: continue
            r=np.random.default_rng([SEED,j]); w,V=np.linalg.eigh(A@S@A.T*E); keep=w>1e-7*w.max(); w,V=w[keep],V[:,keep]; sig=np.sqrt((((im-mu)@A.T)**2).mean()); C=[]
            for ii,x in enumerate(im):
                for nz in NOISE:
                    e=A@mu-(A@x+nz*sig*r.standard_normal(len(A))); u=V.T@e; a_=(w*u*u).sum()/(w*w*u*u).sum(); gain=(w*u*u).sum()*a_
                    for s in SC:
                        for f in FR:
                            T=seen.get((dn,on,cn,str(ii),nz,s,f),np.nan)
                            if 6<=T<=15: C.append((T,ii,nz,s,f,u*u,s*w,(u*u).sum()-(2*f-f*f)*gain))
            C.sort(key=lambda q:q[0]); pick=sorted(set(np.linspace(0,len(C)-1,min(PER,len(C))).round().astype(int)))
            for q in pick:
                T,ii,nz,s,f,u2,v,t=C[q]; O.append((j,len(w),ii,nz,s,f,T,exact2(t,u2,v)/L2,lnF(np.array([t]),u2,v,161)[0]/L2,refined(t,u2,v)/L2,bound(t,u2,v)/L2,gauss(t,u2,v)/L2,linear(t,u2,v)/L2))
np.save(f'{os.path.dirname(os.path.abspath(__file__))}/v/v_{part}.npy',np.array(O)); print(part,len(O))
