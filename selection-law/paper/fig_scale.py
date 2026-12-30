"""fig_scale.py : count against proposal scale for three alignments of one spectrum (exact integrals and the law; no new test)."""
import sys,os,numpy as np,matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
H=os.path.dirname(os.path.abspath(__file__)); sys.path[:0]=[H+'/../math',H+'/../math_v4']; from law import refined; from exact2 import exact2; from scipy.optimize import brentq
exec(open(H+'/style.py').read())
k=12; p=10**(-1.5*np.linspace(0,1,k)); p/=p.sum(); eta=.5; L=np.log(2); top=np.zeros(k); top[0]=1; bot=top[::-1]; mid=np.full(k,1/k)
f,a=plt.subplots(figsize=(3.3,1.9)); r=1/eta-1
for u2,c,l in((bot,C['slope'],'offset along smallest $p_i$'),(mid,C['gauss'],'spread evenly'),(top,C['law'],'offset along largest $p_i$')):
    g=lambda w:(u2/(1+w*p)).sum()-eta; w=brentq(g,1e-9,1e9); s2=(w*p*u2/(1+w*p)**2).sum()/(p/(1+w*p)).sum(); Is=.5*np.log1p(w*p).sum()
    x=np.geomspace(1/16,16,60); a.plot(np.sqrt(x*s2),[refined(eta,u2,q*s2*p)/L for q in x],color=c,label=l); z=np.geomspace(1/12,12,9); ex=[exact2(eta,u2,q*s2*p)/L for q in z]; a.plot(np.sqrt(z*s2),ex,'o',ms=3,color=c)
    a.plot(np.sqrt(s2),Is/L,'_',ms=9,mew=1.4,color='k'); print(l,'sigma*',np.sqrt(s2),'I* bits',Is/L,'law',refined(eta,u2,s2*p)/L,'numerical',exact2(eta,u2,s2*p)/L)
a.set_xscale('log'); a.set_xticks([.25,.5,1,2,4,8]); a.set_xticklabels(['.25','.5','1','2','4','8']); a.minorticks_off(); a.set_yscale('log',base=2); a.set_ylim(1,300); a.set_yticks([1,2,4,8,16,32,64]); a.set_yticklabels([1,2,4,8,16,32,64]); a.set_xlabel(r'proposal scale $\sigma$'); a.set_ylabel(r'$\log_2N^*$'); a.legend(fontsize=6.2,loc='upper left',handlelength=1.2,ncol=1,borderaxespad=0); save(f,'fig5')
