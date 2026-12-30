"""run6.py PART NPARTS : controlled problems in which five alignments share one proposal (identical v). Rule in PROTOCOL.md."""
import sys,os,csv,numpy as np
from scipy.optimize import brentq
P=os.path.dirname(os.path.abspath(__file__)); sys.path[:0]=[P+'/../math',P+'/../math_v4']; part,npart=int(sys.argv[1]),int(sys.argv[2])
from law import refined,bound,gauss,linear; from exact2 import exact2
src=open(P+'/../math/sweep.py').read(); ns={'np':np}; exec(src[src.index('def spectrum'):src.index('FA=[')],ns); spectrum,align=ns['spectrum'],ns['align']
FA=['exp','twolevel','wishart','power1.5','cond1e3']; AL=['random','sqrt','single','top','bottom']; r=np.random.default_rng(20270101); W=csv.writer(open(f'{P}/m6_{part}.csv','w')); n=0; L=np.log(2)
for k in(3,12,48,100):
    for f in FA:
        p=spectrum(f,k,r); U=[align(a,p,r) for a in AL]
        for eta in(.7,.35,.1):
            s2=[]
            for u2 in U: w=np.exp(brentq(lambda lw:(u2/(1+np.exp(lw)*p)).sum()-eta,-20,60)); s2.append((w*p*u2/(1+w*p)**2).sum()/(p/(1+w*p)).sum())
            g=np.exp(np.mean(np.log(s2)))
            for c in(.25,1.,4.):
                n+=1
                if n%npart!=part: continue
                v=c*g*p
                for a,u2 in zip(AL,U): W.writerow([k,f,eta,c,a]+['%.10g'%x for x in(exact2(eta,u2,v)/L,bound(eta,u2,v)/L,refined(eta,u2,v)/L,gauss(eta,u2,v)/L,linear(eta,u2,v)/L)])
