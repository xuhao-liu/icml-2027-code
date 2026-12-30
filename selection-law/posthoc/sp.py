"""after the test: how much each ingredient of the law matters. I and lambda come from the stored columns."""
import csv,os,numpy as np
from scipy.special import log_ndtr
H=os.path.dirname(os.path.abspath(__file__))+'/..'; L=np.log(2); g=np.euler_gamma
def show(n,ex,bd,law,lam,ok):
    b=bd*L; I=b-1+np.exp(-b); lG=lam**2/2+log_ndtr(-lam); f={'law':law*L,'I only (exponent)':I,'I+ln(1+lam)':I+np.log1p(lam),'saddle point, N P=1':I-lG,'classical prefactor ln(lam sqrt(2 pi)), N P=1':I+np.log(lam*np.sqrt(2*np.pi)),'classical prefactor minus gamma':I+np.log(lam*np.sqrt(2*np.pi))-g}
    for k,v in f.items(): e=np.abs(v/L-ex)[ok]; print(f'{n:10s} {k:48s} median {np.median(e):.3f} 95% {np.quantile(e,.95):.3f} max {e.max():.3f}')
R=[r for i in range(5) for r in csv.reader(open(f'{H}/math/t{i}.csv'))]; X=np.array([[float(x) for x in r[5:]] for r in R]); ex=X[:,0]; show('controlled',ex,X[:,1],X[:,2],X[:,6],(ex>1)&(ex<=400))
R=[r for i in range(6) for r in csv.reader(open(f'{H}/inverse/test_{i}.csv'))]; X=np.array([[float(x) for x in r[3:]] for r in R]); T=X[:,4]; ok=(T>=6)&(T<=15); show('inverse',T,X[:,7],X[:,6],X[:,14],ok)
it=X[:,11]; m=np.isfinite(it); print('integral checks',m.sum(),'in range',(m&ok).sum(),'median |diff| %.4f, 95%% %.3f, max %.3f'%(np.median(np.abs(T-it)[m]),np.quantile(np.abs(T-it)[m],.95),np.abs(T-it)[m].max()),'signed median %.4f'%np.median((T-it)[m]))
z=m&ok; print('law error against the integral, in range: median %.3f'%np.median(np.abs(X[z,6]-it[z])))
def branch(n,ex,bd,law,lam,ok):
    b=bd*L; I=b-1+np.exp(-b); f3=(I-lam**2/2-log_ndtr(-lam)-g)/L; a=(bd>=law-1e-3)&ok; e=np.abs(f3-ex); print(n,'lower-bound branch active in',a.sum(),'of',ok.sum(),'| formula (iii) alone: median %.3f 95%% %.3f max %.3f'%(np.median(e[ok]),np.quantile(e[ok],.95),e[ok].max()),'| largest lambda with that branch %.2f'%(lam[a].max() if a.any() else 0))
branch('inverse',T,X[:,7],X[:,6],X[:,14],ok); lo=T<6
print('inverse counts below 2^6: n',lo.sum(),*['%s median %.3f 95%% %.3f;'%(k,np.median(np.abs(np.minimum(X[lo,j],60)-T[lo])),np.quantile(np.abs(np.minimum(X[lo,j],60)-T[lo]),.95)) for k,j in(('law',6),('gauss',8),('slope',9),('pilot',12))])
R=[r for i in range(5) for r in csv.reader(open(f'{H}/math/t{i}.csv'))]; Y=np.array([[float(x) for x in r[5:]] for r in R]); branch('controlled',Y[:,0],Y[:,1],Y[:,2],Y[:,6],(Y[:,0]>1)&(Y[:,0]<=400))
