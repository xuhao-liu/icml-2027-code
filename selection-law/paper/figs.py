"""figs.py : every figure of the paper from the frozen outputs (math/t*.csv, inverse/test_*.csv, bbob/T*_*.csv). No new experiment."""
import sys, csv, glob, collections, os, numpy as np, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from matplotlib.patches import Ellipse, Circle
H=os.path.dirname(os.path.abspath(__file__)); sys.path[:0]=[H+'/../math',H+'/../math_v4']
from law import refined, rate, bound; from exact2 import exact2, lnF
exec(open(H+'/style.py').read()); L2=np.log(2); num={}
# ---- figure 1: same spectrum, two orientations
k=12; p=np.linspace(0,1,k); p=10**(-1.5*p); p/=p.sum(); u2a=np.r_[np.full(3,.3),np.full(k-3,.1/(k-3))]; u2b=u2a[::-1]; s2=.35; eta=.5
f,ax=plt.subplots(1,2,figsize=(3.3,1.6),gridspec_kw=dict(width_ratios=[1,1.3],wspace=.62)); a=ax[0]
for ang,c in((35,C['law']),(125,C['slope'])):
    for r,al in((1,.35),(2,.18),(3,.1)): a.add_patch(Ellipse((0,0),2*r*.62,2*r*.2,angle=ang,color=c,alpha=al,lw=0))
o=np.array([np.cos(np.radians(35)),np.sin(np.radians(35))])*2.1; a.add_patch(Circle(o,.75,fill=False,ec='k',lw=.8,ls='--')); a.plot(*o,'k*',ms=5); a.plot(0,0,'ko',ms=2.5)
a.text(o[0],o[1]+.88,'target cost',ha='center',fontsize=6.5); a.text(.15,-2.35,'start',ha='center',fontsize=6.5); a.plot([.05,.13],[-.15,-1.95],color='.4',lw=.5); a.set_xlim(-2.1,2.7); a.set_ylim(-2.4,2.8); a.set_aspect('equal'); a.axis('off'); a.set_title('(a)',fontsize=8,loc='left')
a=ax[1]; g=np.arange(0,31); cnt=[]
for u2,c,l in((u2a,C['law'],'aligned'),(u2b,C['slope'],'misaligned')):
    v=s2*p; top=u2.sum()+v.sum(); y=np.unique(np.r_[np.linspace(1e-4,top,600),np.linspace(top,top*4,200)]); lf=np.maximum.accumulate(lnF(y,u2,v,161)); l1=np.log(np.maximum(-np.log1p(-np.minimum(np.exp(lf),1-1e-15)),1e-320)); l1=np.where(lf<-30,lf,l1)
    e=[y[0]+np.trapezoid(np.exp(-np.exp(np.minimum(j*L2+l1,50))),y) for j in g]; a.plot(g,e,color=c,label=l); n=exact2(eta,u2,v)/L2; r=refined(eta,u2,v)/L2; cnt.append((n,r)); a.plot([r],[eta],'o',mfc='w',mec=c,ms=4.5,zorder=5)
a.axhline(eta,color='k',lw=.8,ls='--'); a.text(30.5,eta-.12,'target',ha='right',fontsize=6.5); a.set_xlabel(r'samples $\log_2N$'); a.set_ylabel('mean best cost'); a.set_ylim(0,1.45); a.set_xticks([0,10,20,30]); a.legend(loc='upper right',handlelength=1.2); a.set_title('(b)',fontsize=8,loc='left'); save(f,'fig1'); num['fig1']=cnt
# ---- figure 2: controlled test
R=[r for i in range(5) for r in csv.reader(open(f'{H}/../math/t{i}.csv'))]; X=np.array([[float(x) for x in r[3:]] for r in R]); ex=X[:,2]; ok=np.isfinite(ex)&(ex>1)&(ex<=400); lam=X[:,8]
f,ax=plt.subplots(1,3,figsize=(6.75,1.85),gridspec_kw=dict(wspace=.42)); a=ax[0]
for j,n,l in((6,'slope','slope only'),(5,'gauss','mean and variance'),(3,'bound','lower bound (i)'),(4,'law','law')): a.plot(ex[ok],np.minimum(X[ok,j],700),'.',ms=2.2,color=C[n],label=l,alpha=.6,rasterized=True)
a.plot([1,400],[1,400],'k-',lw=.6); a.set_xscale('log'); a.set_yscale('log'); a.set_ylim(.6,800); a.set_xlabel(r'reference $\log_2N$'); a.set_ylabel(r'predicted $\log_2N$'); a.legend(markerscale=3,loc='upper left',handletextpad=.1,fontsize=5.8,borderaxespad=0,labelspacing=.2); a.set_ylim(.6,6000); a.set_title('(a)',fontsize=8,loc='left')
re_=np.concatenate([np.load(f'{H}/../math_v4/refrozen_{i}.npy') for i in range(4)]); num['recomputed truth: cells, max change (bits)']=(len(re_),np.abs(re_[:,0]-re_[:,1]).max())
a=ax[1]; rem=(ex-X[:,4])*L2; I=np.array([0.]*len(ex)); lawraw=None
from scipy.special import log_ndtr
# remainder of formula (iii) itself, without the maximum with the bound: ln N = I - lam^2/2 - ln Phi(-lam) - gamma; I recovered from the bound column
lb=X[:,3]*L2; I=lb-1+np.exp(-lb); f3=I-lam**2/2-log_ndtr(-lam)-.5772156649; rr=(ex*L2-f3); ln_=re_[:,3]; r2_=re_[:,0]*L2-(re_[:,2]*L2-ln_**2/2-log_ndtr(-ln_)-.5772156649); num['remainder*(1+lam^2), recomputed truth']=((r2_*(1+ln_**2)).min(),(r2_*(1+ln_**2)).max()); a.plot(ln_,r2_,'.',ms=2.2,color=C['law'],rasterized=True); xx=np.linspace(.45,lam[ok].max(),200); B=.6; a.plot(xx,B/(1+xx**2),'k--',lw=.7); a.plot(xx,-B/(1+xx**2),'k--',lw=.7); a.set_xlabel(r'$\lambda$'); a.set_ylabel(r'$\ln N-$ formula (nats)'); a.set_xscale('log'); a.set_ylim(-.45,.55); a.set_title('(b)',fontsize=8,loc='left')
num['remainder*(1+lam^2) range']=((rr*(1+lam**2))[ok].min(),(rr*(1+lam**2))[ok].max()); num['ln N - I - ln(1+lam) range']=((ex*L2-I-np.log1p(lam))[ok].min(),(ex*L2-I-np.log1p(lam))[ok].max()); num['cells']=ok.sum(); num['lam range']=(lam[ok].min(),lam[ok].max())
d=(ex*L2-I)[ok]; num['ln N - I max']=d.max()
a=ax[2]; R6=[r for i in range(6) for r in csv.reader(open(f'{H}/../math_m6/m6_{i}.csv'))]; X6=np.array([[float(x) for x in r[5:]] for r in R6]); e6=X6[:,0]; G=collections.defaultdict(list); [G[tuple(r[:4])].append(i) for i,r in enumerate(R6) if 1<e6[i]<=400]; P=np.array([(i,j) for v in G.values() for i in v for j in v if i<j])   # supplementary test M6: identical proposals
for j,n in((4,'slope'),(3,'gauss'),(2,'law')): a.plot(e6[P[:,0]]-e6[P[:,1]],np.clip(np.minimum(X6[P[:,0],j],1e4)-np.minimum(X6[P[:,1],j],1e4),-400,400),'.',ms=1.6,color=C[n],alpha=.5,rasterized=True)
m=np.abs(e6[P[:,0]]-e6[P[:,1]]).max(); a.plot([-m,m],[-m,m],'k-',lw=.6); a.set_ylim(-400,400); a.set_xlabel(r'reference difference (bits)'); a.set_ylabel('predicted (bits)'); a.set_title('(c)',fontsize=8,loc='left'); num['pairs math M6']=len(P); save(f,'fig2')
# ---- figure 3: inverse problems
Q=[l.strip().split(',') for z in sorted(glob.glob(f'{H}/../inverse/test_[0-9]*.csv')) for l in open(z)]; Y=np.array([[float(z) for z in q[3:]] for q in Q]); T=Y[:,4]; ok=(T>=6)&(T<=15); op=np.array([q[1] for q in Q])
f,ax=plt.subplots(1,3,figsize=(6.75,1.85),gridspec_kw=dict(wspace=.42,width_ratios=[1,1.35,1])); a=ax[0]
for j,n,l in((9,'slope','slope only'),(8,'gauss','mean and variance'),(6,'law','law')): a.plot(T[ok],np.minimum(Y[ok,j],40),'.',ms=1.4,color=C[n],alpha=.4,label=l,rasterized=True)
a.plot(np.linspace(6,15,99),np.linspace(6,15,99),'k-',lw=.8,zorder=9); a.set_yscale('log'); a.set_ylim(2,130); a.set_yticks([2,4,8,16,32]); a.set_yticklabels([2,4,8,16,32]); a.minorticks_off(); a.set_xlabel(r'measured $\log_2N$'); a.set_ylabel(r'predicted $\log_2N$'); a.set_xticks([6,9,12,15]); a.legend(markerscale=5,loc='upper left',handletextpad=.1,fontsize=5.8,borderaxespad=0,labelspacing=.2); a.set_title('(a)',fontsize=8,loc='left')
a=ax[1]; names=[('motion','motion\nblur'),('pool4','4x down-\nsampling'),('fourier','partial\nFourier'),('gaussian','random\nprojection')]
for i,(o,l) in enumerate(names):
    for q,(j,n) in enumerate(((6,'law'),(7,'bound'),(9,'slope'),(8,'gauss'),(12,'gpd'))): e=np.abs(np.minimum(Y[:,j],60)-T)[ok&(op==o)]; a.bar(i+(q-2)*.16,np.median(e),.15,color=C[n],label={'law':'law','bound':'lower bound','slope':'slope only','gauss':'mean and variance','gpd':'1,024 pilot samples'}[n] if i==0 else None)
a.set_yscale('log'); a.set_xticks(range(4)); a.set_xticklabels([l for _,l in names],fontsize=6); a.set_ylabel('median |error| (bits)'); a.set_ylim(.05,150); a.legend(ncol=2,loc='upper center',fontsize=5.8,handlelength=.9,columnspacing=.8,handletextpad=.3); a.set_title('(b)',fontsize=8,loc='left')
a=ax[2]; G=collections.defaultdict(list); [G[tuple(q[:3])+tuple(Y[i,1:4])].append(i) for i,q in enumerate(Q) if ok[i]]; P=np.array([(i,j) for v in G.values() for i in v for j in v if i<j]); P=P[np.random.default_rng(0).permutation(len(P))[:4000]]
for j,n in((9,'slope'),(8,'gauss'),(6,'law')): a.plot(T[P[:,0]]-T[P[:,1]],np.clip(np.minimum(Y[P[:,0],j],60)-np.minimum(Y[P[:,1],j],60),-14,14),'.',ms=1.4,color=C[n],alpha=.4,rasterized=True)
a.plot([-9,9],[-9,9],'k-',lw=.6); a.set_ylim(-14,14); a.set_xlabel('measured difference (bits)'); a.set_ylabel('predicted (bits)'); a.set_title('(c)',fontsize=8,loc='left'); save(f,'fig3')
g=np.interp; full=Y[:,3]==1.; num['inverse cells']=len(T); num['inverse in range']=ok.sum()
# ---- figure 4: BBOB error against the fit quality known before the search
R=[l.strip().split(',') for d in(5,10,20) for z in sorted(glob.glob(f'{H}/../bbob/T{d}_*.csv')) for l in open(z)]; sn=np.array([r[3] for r in R]); X=np.array([[float(x) for x in r[5:]] for r in R]); r2,mean=X[:,1],X[:,2]; B=X[:,6:].reshape(len(R),5,5); un=sn!='iso'; j=2
E=[np.abs(np.log(np.maximum((mean-B[:,i+1,j])/(mean-B[:,0,j]),1e-2))) for i in range(4)]; ed=[-9,.5,.8,.9,.95,.99,.999,1.01]; lab=['<.5','.5–.8','.8–.9','.9–.95','.95–.99','.99–.999','>.999']
f,a=plt.subplots(figsize=(3.3,1.75))
for i,n,l in((0,'law','quadratic fit + law'),(2,'slope','same fit, slope only'),(1,'gauss','same fit, mean and variance'),(3,'gpd','extrapolation from its own samples')): a.plot(range(7),[np.nanmedian(E[i][un&(r2>=ed[q])&(r2<ed[q+1])]) for q in range(7)],'o-',ms=3,color=C[n],label=l,ls='--' if n=='gpd' else '-')
a.axvline(3.5,ymax=.78,color='.6',lw=.7,ls=':'); a.set_xticks(range(7)); a.set_xticklabels(lab,fontsize=6.3); a.set_yscale('log'); a.set_xlabel(r'$R^2$ of the quadratic fit'); a.set_ylabel('median |ln gain ratio|'); a.set_ylim(.006,9); a.legend(fontsize=5.8,loc='upper center',ncol=2,columnspacing=.9,handlelength=1.6); save(f,'fig4'); num['bbob bins']=[int((un&(r2>=ed[q])&(r2<ed[q+1])).sum()) for q in range(7)]
for a,b in num.items(): print(a,b)
