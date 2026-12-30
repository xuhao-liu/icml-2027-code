"""replay check of a finished command: Rc full replays (feedback on, other seeds than the judge) of the command scaled by each factor; per clip the factor with the lowest score is kept.
usage: guard.py first m T out feedback(g/gy) factors Rc file.pt ...      prints the judged error (16 replays) before and after the check"""
import os,sys,json; P_='/data/private/user8/opensource/icml_exec_rate/'; sys.path[:0]=[P_+'pilot26',P_+'pilot8',P_+'pilot23',P_+'pilot20',P_+'pilot10']; A_=sys.argv; sys.argv=['x','r','n','o']; from rj import *; from fbr import replay; sys.argv=A_
HG=os.environ.get('TRK')=='h'
if HG: sys.path.insert(0,P_+'pilot11'); from hg import HTTC,ema; TTC=HTTC
from dim_src import other; first,m,T=map(int,sys.argv[1:4]); out=sys.argv[4]; g,gy=map(float,sys.argv[5].split('/')); FA=[float(v) for v in sys.argv[6].split(',')]; Rc=int(sys.argv[7]); Q=other(os.environ['SRC'],first,m,T); Q=ema(Q) if HG else Q; oJ=TTC(m*16); oC=TTC(m*Rc); R={}
gm=lambda x:float(np.exp(np.log(x).mean())); ar=np.arange(m)
def judge(nm,U): a=replay(oJ,Q,U,g,R=16,gy=gy,parts=True); R[nm]=dict(glob=a[0].tolist(),loc=a[1].tolist(),fall=a[2].tolist()); json.dump(R,open(out+'.json','w')); print(f'{nm:44s} global {a[0].mean():.2f} geometric {gm(a[0]):.2f} | local {a[1].mean():.2f} | falls {100*a[2].mean():.1f}%',flush=True)
for f in sys.argv[8:]:
    U=torch.load(f)['U'].to(D); C=[replay(oC,Q,U*s,g,R=Rc,gy=gy,seed=77) for s in FA]; judge(f,U)
    for wf in (0.,.5):
        sc=np.stack([c[0]+3*c[1]+1e3*wf*c[2] for c in C],1); k=sc.argmin(1); print('   factor chosen',dict(zip(FA,np.bincount(k,minlength=len(FA)).tolist()))); judge(f+f':check{wf:g}',U*torch.tensor(np.array(FA)[k],device=D).float()[:,None,None])
print('JOB_OK')
