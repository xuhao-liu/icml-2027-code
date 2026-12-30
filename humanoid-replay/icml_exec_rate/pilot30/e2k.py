"""whole commands: parallel CEM (8 passes x 40 rollouts) against joint steps of the learned response, both followed by the same correction run.
usage: e2e.py first m T out resp arm ...    arm = cem | lams|refreshes|block|passes|wg     env TRK=h: second tracker, MB clips per batch (joint), default 1
robot-steps = control steps x robots of every simulator call (settling runs included), counted by a wrapper; time = search only and correction only, GPU synchronised"""
import os,sys,time,json; P_='/data/private/user8/opensource/icml_exec_rate/'; sys.path[:0]=[P_+'pilot29',P_+'pilot28',P_+'pilot27',P_+'pilot8',P_+'pilot24',P_+'pilot23',P_+'pilot20',P_+'pilot10']; A_=sys.argv; sys.argv=['x','r','n','o']; os.environ.setdefault('FAST','1'); import rj; from rj import *; from rk import srch8,polish; from fuse import fuse; from fbr import replay; from audit import seqf; from p10 import par,bake,score,fresh; sys.argv=A_
first,m,T=map(int,sys.argv[1:4]); out=sys.argv[4]; resp=sys.argv[5]; HG=os.environ.get('TRK')=='h'; MB=int(os.environ.get('MB','1'))
if HG: sys.path.insert(0,P_+'pilot11'); from hg import HTTC,ema; TTC=HTTC
CNT=[0]; base=TTC.run
def run_(s,cmd,ref,H,*a,**k): CNT[0]+=H*s.n; return base(s,cmd,ref,H,*a,**k)
TTC.run=run_
from dim_src import other; Q=other(os.environ['SRC'],first,m,T) if os.environ.get('SRC') else fresh(first,m,T); Q=ema(Q) if HG else Q; m=len(Q); W=len(range(0,T-1,20)); G=T//KN+6; LOC=float(os.environ.get('LOC','0')); o8=TTC(m*int(os.environ.get('RP','16'))); pad=lambda U:torch.nn.functional.pad(U[:,:G],(0,0,0,max(0,G-U.shape[1]))); R={}; [R.update({k:v for k,v in json.load(open(f)).items() if k[:3]=='cem'}) for f in os.environ.get('OLD','').split(',') if f]; ix=np.random.default_rng(0).integers(0,m,(4000,m)); rp0=JR(resp); ge=torch.Generator(device=D).manual_seed(5)
MEAN=lambda c:rp0(c).mean(0,keepdim=True).expand(len(c),-1,-1) # one response for all windows (their average): the context is thrown away
SHUF=lambda c:rp0(c[torch.randperm(len(c),generator=ge,device=D)]) # every window gets the response of another window
FB=[tuple(float(x) for x in v.split('/')) for v in os.environ.get('FB','0/0,.25/0' if HG else '0/0,.8/.3').split(',')]; RP=int(os.environ.get('RP','16'))
CF=[float(v) for v in os.environ.get('CF','1,.6,.3,0').split(',')]; CR=int(os.environ.get('CR','4'))
def check(U):
    """replay check: every clip keeps the scaling of its edit with the lowest score over CR replays with feedback (seeds differ from the judge)"""
    g_,gy=[f for f in FB if f[0]][0]; oC=TTC(m*CR); replay(oC,Q[:,:42],U,g_,R=CR,gy=gy,seed=1); CNT[0]=0; t=sync(); C=[replay(oC,Q,U*f,g_,R=CR,gy=gy,seed=77,loc=LOC) for f in CF]; k=np.stack([c[0]+3*c[1]+500*c[2] for c in C],1).argmin(1); t=sync()-t; print('   scaling kept',dict(zip(CF,np.bincount(k,minlength=len(CF)).tolist())),flush=True); del oC; torch.cuda.empty_cache(); return U*torch.tensor(np.array(CF)[k],device=D).float()[:,None,None],t,CNT[0]
def show(nm,U,t,st):
    U=pad(U[:,:G])
    if nm[:4]=='chk@':
        if os.environ.get('RAW'): show(nm[4:],U,t,st)
        U,t2,s2=check(U); t+=t2; st+=s2
    if nm[:4]=='ref@':
        if os.environ.get('RAW'): show(nm[4:],U,t,st)
        g_,gy=[f for f in FB if f[0]][0]; CNT[0]=0; t2=sync(); U=refine(TTC,Q,U,[1.,.6,.3,0.],2,8,.1,0.,8,8,g_,gy); U=pad(U[:,:G]); t+=sync()-t2; st+=CNT[0]
    for g_,gy in FB:
        a=replay(o8,Q,U,g_,R=RP,gy=gy,loc=LOC,parts=True); k=f'{nm}~{g_:g}/{gy:g}'; R[k]=dict(glob=a[0].tolist(),loc=a[1].tolist(),fall=a[2].tolist(),bias=a[3].tolist(),var=a[4].tolist(),t=t,steps=st); json.dump(R,open(out+'.json','w')); g=a[0]; print(f'{k:36s} | global {g.mean():.2f} [{np.quantile(g[ix].mean(1),.025):.2f},{np.quantile(g[ix].mean(1),.975):.2f}] geometric {np.exp(np.log(g).mean()):.2f} | local {a[1].mean():.2f} | falls {100*a[2].mean():.1f}% | pelvis offset rms cm: repeatable {max(a[3].mean(),0)**.5:.1f} replay-to-replay {a[4].mean()**.5:.1f} | robot-steps per window {st/(m*W):.0f} | search s per clip {t/m:.1f}',flush=True)
    torch.save(dict(U=U.cpu()),f'{out}_{nm.replace("|","_").replace(",","-").replace("/","_")}.pt')
def sync(): torch.cuda.synchronize(); return time.time()
from sl import sl
from pilc3 import ilc,refine
from infs import inf
import infj
from trj import trj
import ttc4; _c0=ttc4.cem; ttc4.cem=lambda j,V,ne=9: _c0(j,V,ne if j.shape[1]>=40 else max(2,round(j.shape[1]*9/40)))
for a in sys.argv[6:]:
    O=[]; torch.manual_seed(0); full=a; rp=rp0; a=a[4:] if a[:4] in ('chk@','ref@') else a
    if a[:5] in ('mean@','shuf@'): rp=MEAN if a[0]=='m' else SHUF; a=a[5:]
    if a=='none': show(full,torch.zeros(m,G,35,device=D),1e-9,0); continue
    if a[:4]=='seq:': # sequential receding-horizon search (TTCO): iterations,rollouts,horizon,executed
        I_,NN,H_,E_=map(int,a[4:].split(',')); import audit; cem0=_c0; audit.cem=lambda j,V,NN=NN: cem0(j,V,9 if NN==80 else max(2,round(NN*9/40))); o=TTC(m*NN); CNT[0]=0; t=sync(); U=seqf(o,Q,I_,NN,H_,E_,1,2)[0]; t=sync()-t; st=CNT[0]; del o; torch.cuda.empty_cache(); show(full,U,t,st); continue
    if a[:3]=='sl:': # sl:lams|passes|hold[|gain]
        l,p_,ho,lm=(a[3:].split('|')+['0'])[:4]; lm=float(lm)*1e-4; lams=[float(v)*(1 if lm else 1e-4) for v in l.split(',')]; o1,oL=TTC(m),TTC(m*len(lams)); sl(o1,oL,Q[:,:42],rp,1,lams,lmin=lm); CNT[0]=0; t=sync(); OUT={}; U=sl(o1,oL,Q,rp,int(p_),lams,float(ho),lmin=lm,out=OUT); t=sync()-t; st=CNT[0]; X=OUT['X']; q_=min(X.shape[1],T-1); d=X[:,:q_:4]; r_=Q[:,1:q_+1:4]; e_=(o1.pts(d.reshape(-1,36))-o1.pts(r_.reshape(-1,36))).norm(dim=-1).view(m,-1,14).mean(2)*100; print(f'   {full} inside the search run (feedback through planning): global mean {float(e_.mean()):.2f} geometric {float(e_.mean(1).log().mean().exp()):.2f} | falls {float(((d[...,2]-r_[...,2]).abs()>.25).any(1).float().mean())*100:.1f}%',flush=True); del o1,oL; torch.cuda.empty_cache(); show(full,U,t,st); continue
    if a[:4]=='ilc:': # model-free iterative learning on the whole motion: ilc:al/ag/delay/iterations/copies (always runs with the feedback on, its replays are its check)
        al,ag,dl,dg_,I_,R_=[float(v) for v in a[4:].split('/')]; I_,R_=int(I_),int(R_); g_,gy=[f for f in FB if f[0]][0]; o=TTC(m*R_); v=lambda x:torch.full((m,),x,device=D); CNT[0]=0; t=sync(); U=ilc(o,Q,v(al),v(ag),v(dl),I_,g_,gy,R=R_,dg=v(dg_))[0]; t=sync()-t; st=CNT[0]; del o; torch.cuda.empty_cache(); show(full,U,t,st); continue
    if a[:4]=='old:': # a command saved by an earlier run on the same clips
        show(full,torch.load(a[4:])['U'].to(D),1e-9,0); continue
    if a[:4]=='inf:': # informed score-only rival: passes,directions
        pp,nd=map(int,a[4:].split(',')); k=min(m,MB); o1,oN=TTC(k*W),TTC(k*W*2*nd); inf(o1,oN,Q[:k],1,rp,nd); CNT[0]=0; t=sync()
        for s in range(0,m,k): y=Q[s:s+k]; c=len(y); y=torch.cat((y,y[:1].expand(k-c,-1,-1))); O.append(pad(inf(o1,oN,y,pp,rp,nd))[:c])
        t=sync()-t; st=CNT[0]; del o1,oN; torch.cuda.empty_cache(); show(full,torch.cat(O),t,st); continue
    if a[:4]=='trj:': # per-window editor with the whole trajectory: passes
        pp=int(a[4:]); k=min(m,MB); o1=TTC(k*W); trj(o1,Q[:k],1,rp); CNT[0]=0; t=sync()
        for s in range(0,m,k): y=Q[s:s+k]; c=len(y); y=torch.cat((y,y[:1].expand(k-c,-1,-1))); O.append(pad(trj(o1,y,pp,rp))[:c])
        t=sync()-t; st=CNT[0]; del o1; torch.cuda.empty_cache(); show(full,torch.cat(O),t,st); continue
    if a[:4] in ('jfd:','jex:'): # joint editor fed with projections of the trajectory: directions,passes
        nd,pp=map(int,a[4:].split(',')); md=a[1:3]; k=min(m,MB); oo=(TTC(k*W),TTC(k*W),None); oN=TTC(k*W*2*nd) if md=='fd' else None; f_=lambda y,p_: infj.srchj(oN,nd,md,oo,y,p_,rp,[30e-4],REF=2,block=5,ev=False,wg=.2)[1]; f_(Q[:k],1); infj.LG.clear(); CNT[0]=0; t=sync()
        for s in range(0,m,k): y=Q[s:s+k]; c=len(y); y=torch.cat((y,y[:1].expand(k-c,-1,-1))); O.append(pad(f_(y,pp))[:c])
        t=sync()-t; st=CNT[0]; del oo,oN; torch.cuda.empty_cache(); L_=np.array(infj.LG).reshape(-1,pp,2).mean(0); print('   by pass: share of the trajectory missing',L_[:,0].round(3).tolist(),'relative squared error of the scores gradient',L_[:,1].round(3).tolist(),flush=True); show(full,torch.cat(O),t,st); continue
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
    torch.cuda.empty_cache(); show(full,torch.cat(O),t,st)
print('JOB_OK')
