"""tune the iterative learning rival. usage: ilct.py first m T I out feedback al/ag/delay ...    env TRK=h SRC"""
import os,sys,time; P_='/data/private/user8/opensource/icml_exec_rate/'; sys.path[:0]=[P_+'pilot28',P_+'pilot8',P_+'pilot23',P_+'pilot20',P_+'pilot10']; A_=sys.argv; sys.argv=['x','r','n','o']; from rj import *; from pilc2 import ilc; from fbr import replay; sys.argv=A_
HG=os.environ.get('TRK')=='h'
if HG: sys.path.insert(0,P_+'pilot11'); from hg import HTTC,ema; TTC=HTTC
from dim_src import other; first,m,T,I=map(int,sys.argv[1:5]); out=sys.argv[5]; g,gy=map(float,sys.argv[6].split('/')); C=[tuple(float(x) for x in a.split('/')) for a in sys.argv[7:]]; Q=other(os.environ['SRC'],first,m,T); Q=ema(Q) if HG else Q; n=len(C); QQ=Q.repeat(n,1,1); par=torch.tensor(C,device=D).repeat_interleave(m,0); o=TTC(m*n); t=time.time(); U,b,H=ilc(o,QQ,par[:,0],par[:,1],par[:,2],I,g,gy,dg=par[:,3]); print('seconds',round(time.time()-t)); del o; oJ=TTC(m*8); gm=lambda x:float(np.exp(np.log(np.asarray(x)).mean()))
for i,c in enumerate(C):
    s=slice(i*m,(i+1)*m); a=replay(oJ,Q,U[s],g,R=8,gy=gy,parts=True); print(c,'global by iteration 1,4,8,16,last (geometric)',' '.join(f'{gm(H[k][0][s]):.2f}' for k in (0,3,7,min(15,I-1),I-1)),'local',' '.join(f'{gm(H[k][1][s]):.2f}' for k in (0,3,7,min(15,I-1),I-1)),f'| best iterate judged: global {a[0].mean():.2f} geometric {gm(a[0]):.2f} | local {a[1].mean():.2f} geometric {gm(a[1]):.2f} | falls {100*a[2].mean():.1f}%',flush=True)
torch.save(dict(U=U.cpu(),C=C),out+'.pt'); print('JOB_OK')
