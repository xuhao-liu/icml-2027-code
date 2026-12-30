"""replays with horizontal position feedback at run time: every 0.2 s each robot shifts the command knots it has not read yet by -g*(its own measured offset + change still in the pipe). No serial correction run.
usage: fb.py out first m T gains(list) arm-file ...   ('none' = unedited command; suffix :V = use the corrected command)     env TRK=h, LOC=sd of the position measurement in m (default 0), SRC"""
import os,sys,time,json; P_='/data/private/user8/opensource/icml_exec_rate/'; sys.path[:0]=[P_+'pilot20',P_+'pilot10']; A_=sys.argv; sys.argv=['x','r','n','o']; os.environ.setdefault('FAST','1'); from rj import *; from p10 import fresh; sys.argv=A_
out=sys.argv[1]; first,m,T=map(int,sys.argv[2:5]); HG=os.environ.get('TRK')=='h'; LOC=float(os.environ.get('LOC','0'))
if HG: sys.path.insert(0,P_+'pilot11'); from hg import HTTC,ema; TTC=HTTC
from fbr import replay
from p10 import bake
if __name__=='__main__':
    Q=fresh(first,m,T); Q=ema(Q) if HG else Q; m=len(Q); o=TTC(m*8); res={}; ix=np.random.default_rng(0).integers(0,m,(4000,m))
    for a in sys.argv[6:]:
        if a=='none': U=torch.zeros(m,T//KN+6,35,device=D)
        else:
            B_=a.endswith(':B'); U=torch.load(a[:-2] if B_ else a)['U'].to(D); G=T//KN+6; U=torch.nn.functional.pad(U[:,:G],(0,0,0,max(0,G-U.shape[1])))
            if B_: U=bake(o,Q,U,.5)
        for g in [tuple(float(x) for x in v.split('/')) for v in sys.argv[5].split(',')]:
            e,l,b,bi,va=replay(o,Q,U,g[0],gy=g[1],loc=LOC,parts=True); k=f'{os.path.basename(a)[:40]}|{g[0]:g}|{g[1]:g}'; res[k]=dict(glob=e.tolist(),loc=l.tolist(),fall=b.tolist()); json.dump(res,open(out+'.json','w')); print(f'{k:50s} global {e.mean():.2f} [{np.quantile(e[ix].mean(1),.025):.2f},{np.quantile(e[ix].mean(1),.975):.2f}] median {np.median(e):.2f} | local {l.mean():.2f} | falls {100*b.mean():.1f}% | pelvis offset rms cm: repeatable {max(bi.mean(),0)**.5:.1f} replay-to-replay {va.mean()**.5:.1f}',flush=True)
    print('JOB_OK')
