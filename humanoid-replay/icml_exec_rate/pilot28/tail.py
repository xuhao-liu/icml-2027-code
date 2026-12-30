"""does a short model-free refinement after the learned steps beat the plain scale check at the same cost? usage: tail.py first m T rawU.pt feedback scales/Rs/I/al/ag/dl/dg ...   env TRK=h SRC"""
import os,sys,time; P_='/data/private/user8/opensource/icml_exec_rate/'; sys.path[:0]=[P_+'pilot28',P_+'pilot8',P_+'pilot23',P_+'pilot20',P_+'pilot10']; A_=sys.argv; sys.argv=['x','r','n','o']; from rj import *; from pilc3 import refine; from fbr import replay; sys.argv=A_
HG=os.environ.get('TRK')=='h'
if HG: sys.path.insert(0,P_+'pilot11'); from hg import HTTC,ema; TTC=HTTC
from dim_src import other; first,m,T=map(int,sys.argv[1:4]); U0=torch.load(sys.argv[4])['U'].to(D)[:m]; g,gy=map(float,sys.argv[5].split('/')); Q=other(os.environ['SRC'],first,m,T); Q=ema(Q) if HG else Q; gm=lambda x:float(np.exp(np.log(np.asarray(x)).mean())); oJ=TTC(m*8); S={}
for a in sys.argv[6:]:
    sc,Rs,I,al,ag,dl,dg=a.split('/'); SC=[float(v) for v in sc.split(',')]; t=time.time(); U=refine(TTC,Q,U0,SC,int(Rs),int(I),float(al),float(ag),float(dl),float(dg),g,gy); r=replay(oJ,Q,U,g,R=8,gy=gy); S[a]=dict(U=U.cpu(),r=r); print(f'{a:34s} cost {20*(len(SC)*int(Rs)+int(I))} | global {r[0].mean():.2f} geometric {gm(r[0]):.2f} | local {r[1].mean():.2f} geometric {gm(r[1]):.2f} | falls {100*r[2].mean():.1f}% | s {time.time()-t:.0f}',flush=True); torch.save(S,A_[4].split('/')[-1].split('_')[0]+'_tail.pt')
print('JOB_OK')
