"""which commands should the replay check choose from? the joint steps are run once, every pass is kept, then candidate sets of the same cost are compared.
usage: cand.py first m T resp out feedback p set ...    set = items/replays per item/refinement iterations, item = [scale*]pass (0 = unedited)     env TRK=h SRC MB"""
import os,sys,time; P_='/data/private/user8/opensource/icml_exec_rate/'; sys.path[:0]=[P_+'pilot29',P_+'pilot8',P_+'pilot24',P_+'pilot23',P_+'pilot20',P_+'pilot10']; A_=sys.argv; sys.argv=['x','r','n','o']; os.environ.setdefault('FAST','1'); import rj; from rj import *; from pilc3 import ilc; from fbr import replay; sys.argv=A_
HG=os.environ.get('TRK')=='h'
if HG: sys.path.insert(0,P_+'pilot11'); from hg import HTTC,ema; TTC=HTTC
from dim_src import other; import inspect
first,m,T=map(int,sys.argv[1:4]); out=sys.argv[5]; g,gy=map(float,sys.argv[6].split('/')); p=int(sys.argv[7]); Q=other(os.environ['SRC'],first,m,T); Q=ema(Q) if HG else Q; rp=JR(sys.argv[4]); W=len(range(0,T-1,20)); G=T//KN+6; k=int(os.environ.get('MB','5')); HIST=[]
src=inspect.getsource(rj.srch7); a='    for it in range(p+1):\n'; assert src.count(a)==1; src=src.replace(a,a+'        HIST.append(U.clone())\n'); rj.HIST=HIST; exec(src,rj.__dict__); s7=rj.srch7
f=out+'_hist.pt'
if os.path.exists(f): H=torch.load(f).to(D)
else:
    oo=(TTC(k*W),TTC(k*W),None); O=[]
    for s in range(0,m,k): HIST.clear(); y=Q[s:s+k]; s7(oo,y,p,rp,[float(os.environ.get('LM','30'))*1e-4],REF=2,block=5,ev=False,wg=float(os.environ.get('WG','.2')),upd=float(os.environ.get('UPD','0'))); O.append(torch.stack(HIST)[:,:,:G])
    H=torch.cat(O,1); del oo; torch.save(H.cpu(),f)
print('passes kept',H.shape); gm=lambda x:float(np.exp(np.log(np.asarray(x)).mean())); oJ=TTC(m*8); PD=lambda U:torch.nn.functional.pad(U,(0,0,0,max(0,G-U.shape[1])))
for i in range(p+1): r=replay(oJ,Q,PD(H[i]),g,R=8,gy=gy); print(f'pass {i} alone: global {r[0].mean():.2f} geometric {gm(r[0]):.2f} local {r[1].mean():.2f} falls {100*r[2].mean():.1f}%',flush=True)
for a in sys.argv[8:]:
    it,R,I=a.split('/'); R=int(R); I=int(I); C=[]
    for x in it.split(','): s,q=x.split('*') if '*' in x else ('1',x); C.append(PD(H[int(q)]*float(s)))
    o=TTC(m*R); z=[replay(o,Q,U,g,R=R,gy=gy,seed=77) for U in C]; j=np.stack([c[0]+3*c[1]+500*c[2] for c in z],1).argmin(1); U=torch.stack(C)[torch.tensor(j,device=D),torch.arange(m,device=D)]; del o; v=lambda x:torch.full((m,),float(x),device=D); o=TTC(m)
    if I: U=ilc(o,Q,v(.1),v(0.),v(8),I,g,gy,dg=v(8),U0=U)[0]
    del o; r=replay(oJ,Q,U,g,R=8,gy=gy); print(f'{a:34s} check cost {20*(len(C)*R+I)} | global {r[0].mean():.2f} geometric {gm(r[0]):.2f} | local {r[1].mean():.2f} geometric {gm(r[1]):.2f} | falls {100*r[2].mean():.1f}% | kept {np.bincount(j,minlength=len(C)).tolist()}',flush=True)
print('JOB_OK')
