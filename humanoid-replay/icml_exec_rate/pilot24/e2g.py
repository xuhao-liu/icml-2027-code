"""whole commands: parallel CEM (8 passes x 40 rollouts) against joint steps of the learned response, both followed by the same correction run.
usage: e2e.py first m T out resp arm ...    arm = cem | lams|refreshes|block|passes|wg     env TRK=h: second tracker, MB clips per batch (joint), default 1
robot-steps = control steps x robots of every simulator call (settling runs included), counted by a wrapper; time = search only and correction only, GPU synchronised"""
import os,sys,time,json; P_='/data/private/user8/opensource/icml_exec_rate/'; sys.path[:0]=[P_+'pilot24',P_+'pilot23',P_+'pilot20',P_+'pilot10']; A_=sys.argv; sys.argv=['x','r','n','o']; os.environ.setdefault('FAST','1'); import rj; from rj import *; from rk import srch8,polish; from fuse import fuse; from fbr import replay; from p10 import par,bake,score,fresh; sys.argv=A_
first,m,T=map(int,sys.argv[1:4]); out=sys.argv[4]; resp=sys.argv[5]; HG=os.environ.get('TRK')=='h'; MB=int(os.environ.get('MB','1'))
if HG: sys.path.insert(0,P_+'pilot11'); from hg import HTTC,ema; TTC=HTTC
CNT=[0]; base=TTC.run
def run_(s,cmd,ref,H,*a,**k): CNT[0]+=H*s.n; return base(s,cmd,ref,H,*a,**k)
TTC.run=run_
from dim_src import other; Q=other(os.environ['SRC'],first,m,T) if os.environ.get('SRC') else fresh(first,m,T); Q=ema(Q) if HG else Q; m=len(Q); W=len(range(0,T-1,20)); G=T//KN+6; o8=TTC(m*8); pad=lambda U:torch.nn.functional.pad(U[:,:G],(0,0,0,max(0,G-U.shape[1]))); R={}; [R.update({k:v for k,v in json.load(open(f)).items() if k[:3]=='cem'}) for f in os.environ.get('OLD','').split(',') if f]; ix=np.random.default_rng(0).integers(0,m,(4000,m)); rp=JR(resp)
GS=[float(v) for v in os.environ.get('GS','.8').split(',')]
def show(nm,U,t,st):
    U=pad(U)
    for g_ in GS:
        a=replay(o8,Q,U,g_); k=nm if len(GS)==1 else f'{nm}~{g_:g}'; R[k]=dict(glob=a[0].tolist(),loc=a[1].tolist(),fall=a[2].tolist(),t=t,steps=st); json.dump(R,open(out+'.json','w')); g=a[0]; print(f'{k:36s} feedback {g_:g} | global {g.mean():.2f} [{np.quantile(g[ix].mean(1),.025):.2f},{np.quantile(g[ix].mean(1),.975):.2f}] median {np.median(g):.2f} | local {a[1].mean():.2f} | falls {100*a[2].mean():.1f}% | robot-steps per window {st/(m*W):.0f} | search s per clip {t/m:.1f}',flush=True)
    torch.save(dict(U=U.cpu()),f'{out}_{nm.replace("|","_").replace(",","-")}.pt')
def sync(): torch.cuda.synchronize(); return time.time()
for a in sys.argv[6:]:
    O=[]; torch.manual_seed(0)
    if a=='none': show(a,torch.zeros(m,G,35,device=D),1e-9,0); continue
    if a[:3]=='cem':
        pp,NN=map(int,a.split(':')[1].split(',')) if ':' in a else (8,40); k=max(1,min(m,8192//(W*NN))); o=TTC(k*W*NN); par(o,Q[:1].expand(k,-1,-1),1,NN,40,20); CNT[0]=0; t=sync()
        for s in range(0,m,k): y=Q[s:s+k]; c=len(y); y=torch.cat((y,y[:1].expand(k-c,-1,-1))); O.append(par(o,y,pp,NN,40,20)[:c])
        t=sync()-t; st=CNT[0]; del o
    elif a[:2]=='P:': # P:lams|refreshes|block|passes|wg|polish passes|rollouts|spread
        l,ref,blk,p,wg,pp,NN,sp=a[2:].split('|'); lams=[float(v)*1e-4 for v in l.split(',')]; k=min(m,MB); NN=int(NN); kp=max(1,min(k,8192//(W*NN))); oo=(TTC(k*W),TTC(k*W*len(lams)),None); op=TTC(kp*W*NN); srch7(oo,Q[:k],1,rp,lams,REF=1,block=5,ev=False,wg=float(wg)); polish(op,Q[:1].expand(kp,-1,-1),1,NN,torch.zeros(kp,G,35,device=D),.5); CNT[0]=0; t=sync()
        for s in range(0,m,k):
            y=Q[s:s+k]; c=len(y); y=torch.cat((y,y[:1].expand(k-c,-1,-1))); V=srch7(oo,y,int(p),rp,lams,REF=int(ref),block=int(blk),ev=False,wg=float(wg))[1]
            for s2 in range(0,k,kp): y2=y[s2:s2+kp]; c2=len(y2); q2=lambda v:torch.cat((v,v[:1].expand(kp-c2,-1,-1))); V[s2:s2+c2]=pad(polish(op,q2(y2),int(pp),NN,q2(V[s2:s2+c2]),float(sp)))[:c2,:V.shape[1]] if V.shape[1]<=G else torch.cat((pad(polish(op,q2(y2),int(pp),NN,q2(V[s2:s2+c2]),float(sp)))[:c2],V[s2:s2+c2,G:]),1)
            O.append(V[:c])
        t=sync()-t; st=CNT[0]; del oo,op
    elif a[:2]=='F:': # F:lams|passes|rollouts|wg|spread|decay|elites
        l,p,NN,wg,sp,dec,ne=(a[2:].split('|')+['.2','.5','1','0'])[:7] if a.count('|')<6 else a[2:].split('|'); lams=[float(v)*1e-4 for v in l.split(',')]; NN=int(NN); k=max(1,min(m,MB,8192//(W*NN))); o1=TTC(k*W); oN=TTC(k*W*NN); f_=lambda y,p_:fuse(o1,oN,y,p_,NN,rp,lams,float(wg),float(sp),float(dec),int(ne) or None); f_(Q[:1].expand(k,-1,-1),1); CNT[0]=0; t=sync()
        for s in range(0,m,k): y=Q[s:s+k]; c=len(y); y=torch.cat((y,y[:1].expand(k-c,-1,-1))); O.append(f_(y,int(p))[:c])
        t=sync()-t; st=CNT[0]; del o1,oN
    elif a[:2]=='R:': # R:lams|refreshes|block|passes|wg|copies|dither
        l,ref,blk,p,wg,Rc,sd,xyd=(a[2:].split('|')+['0'])[:8]; xyd=float(xyd)*1e-4; lams=[float(v)*1e-4 for v in l.split(',')]; Rc=int(Rc); k=min(m,MB); oo=(TTC(k*W*Rc),TTC(k*W*Rc*len(lams)),TTC(k*W)); srch8(oo,Q[:k],1,rp,lams,REF=1,Rc=Rc,wg=float(wg)); CNT[0]=0; t=sync()
        for s in range(0,m,k): y=Q[s:s+k]; c=len(y); y=torch.cat((y,y[:1].expand(k-c,-1,-1))); O.append(srch8(oo,y,int(p),rp,lams,REF=int(ref),block=int(blk),wg=float(wg),Rc=Rc,sd=float(sd),seed=s,xyd=xyd)[:c])
        t=sync()-t; st=CNT[0]; del oo
    else:
        l,ref,blk,p,wg=a.split('|'); lams=[float(v)*1e-4 for v in l.split(',')]; k=min(m,MB); oo=(TTC(k*W),TTC(k*W*len(lams)),None); srch7(oo,Q[:k],1,rp,lams,REF=1,block=5,ev=False,wg=float(wg)); CNT[0]=0; t=sync()
        for s in range(0,m,k): y=Q[s:s+k]; c=len(y); y=torch.cat((y,y[:1].expand(k-c,-1,-1))); O.append(srch7(oo,y,int(p),rp,lams,REF=int(ref),block=int(blk),ev=False,wg=float(wg))[1][:c])
        t=sync()-t; st=CNT[0]; del oo
    torch.cuda.empty_cache(); show(a,torch.cat(O),t,st)
for ref in [r for r in R if r[:3]=='cem']:
    b=R[ref]
    for nm in R:
        if nm[:3]!='cem' and nm!='none':
            for q in ('glob','loc'): x,y=np.array(R[nm][q]),np.array(b[q]); r=x[ix].mean(1)/y[ix].mean(1); print(f'  {nm} / {ref} {q} {x.mean()/y.mean():.3f} [{np.quantile(r,.025):.3f},{np.quantile(r,.975):.3f}] one-sided 95% upper {np.quantile(r,.95):.3f}')
            print(f'  steps ratio {b["steps"]/R[nm]["steps"]:.1f}x  search time ratio {b["t"]/R[nm]["t"]:.2f}x  falls {100*np.mean(R[nm]["fall"]):.1f}% against {100*np.mean(b["fall"]):.1f}%')
print('JOB_OK')
