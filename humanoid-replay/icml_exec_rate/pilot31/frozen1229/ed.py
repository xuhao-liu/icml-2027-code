"""editors on whole replays, judged like all earlier runs (16 replays, fbr.replay). usage: ed.py first m T out resp arm ...
arm  gn:iters,M,wg,lam[,lam..][;opt=val..]   opts: r (clip of the step, rms units per knot), fb (feedback in the model 1/0), sel (replays used to re-check the final choice), mom
     none | old:file(s)  (judge a saved command)"""
from wr import *
from dim_src import other
first,m,T=map(int,sys.argv[1:4]); out=sys.argv[4]; resp=sys.argv[5]; HG=os.environ.get('TRK')=='h'
if HG:
    from hg import HTTC,ema
    TTC=HTTC
CNT=[0]; base_=TTC.run
def run_(s,cmd,ref,H,*a,**k): CNT[0]+=H*s.n; return base_(s,cmd,ref,H,*a,**k)
TTC.run=run_
Q=other(os.environ['SRC'],first,m,T); Q=ema(Q) if HG else Q; m=len(Q); g,gy=(.25,0.) if HG else (.8,.3); G=T//KN+6; W=len(range(0,T-1,20)); RP=int(os.environ.get('RP','16')); rp=JR(resp); kw=2*torch.arange(W,device=D); h=head(Q[:,20*torch.arange(W,device=D)]); am=torch.arange(m,device=D); R_={}; f_=out+'.json'
if os.path.exists(f_) and os.environ.get('ADD'): R_=json.load(open(f_))
def sync(): torch.cuda.synchronize(); return time.time()
OO={}
def sims(U,M,seed):
    """U [m,L,G,35], M replays each -> R over robots ordered m,L,M"""
    L=U.shape[1]; n=m*L*M
    if n not in OO: OO.clear(); torch.cuda.empty_cache(); OO[n]=TTC(n)
    return sim(OO[n],Q,am.repeat_interleave(L*M),U.repeat_interleave(M,1).flatten(0,1),g,gy,seed)
def judge(nm,U,t,st):
    o8=TTC(m*RP); a=replay(o8,Q,U,g,R=RP,gy=gy,parts=True); R_[nm]=dict(glob=a[0].tolist(),loc=a[1].tolist(),fall=a[2].tolist(),bias=a[3].tolist(),var=a[4].tolist(),t=t,steps=st); json.dump(R_,open(f_,'w')); x=np.log(a[0]); print(f'{nm:44s} | global {a[0].mean():6.2f} geo {np.exp(x.mean()):6.2f} | local geo {np.exp(np.log(a[1]).mean()):5.2f} | falls {100*a[2].mean():4.1f}% | offset rms cm repeatable {max(a[3].mean(),0)**.5:5.1f} replay {a[4].mean()**.5:5.1f} | steps/window {st/(m*W):6.0f} | s/clip {t/m:.1f}',flush=True); torch.save(dict(U=U.half().cpu()),f'{out}_{nm.replace("/","_").replace(":","-")}.pt'); del o8; torch.cuda.empty_cache()
def wsc(R,m): return (R["glob"]+3*R["loc"]+500*R["bad"]).view(m,-1)
def mean_lin(R,sel,M):
    """linearisation of the chosen command of every clip from its M replays: mean error, mean offset, one representative replay. sel [m] index of the first replay"""
    ix=sel[:,None]+torch.arange(M,device=D); e,ok=winerr(R['E'][ix.flatten()],R['off'][ix.flatten()],h.repeat_interleave(M,0)); e=(e*SQ).view(m,M,W,420).mean(1); o=R['off'][ix.flatten()].view(m,M,-1,2)[:,:,kw].mean(1); c=pick(R,sel); c['sat']=R['sat'][ix.flatten()].view(m,M,-1,2).mean(1).round(); return dict(e=e,o=o,ok=ok,c=c)
def gn(it,M,wg,lams,fb=1.,wl=1.,r=0.,sel=0,mult=4.,**kw_):
    L=len(lams); o1=TTC(m*W); U=torch.zeros(m,G,35,device=D); R=sims(U[:,None],M,100); s0=wsc(R,m).mean(1); lin=mean_lin(R,am*M,M); mu=torch.ones(m,device=D); tr=[R['glob'].view(m,M).mean(1).log().mean().exp().item()]; fl=[R['bad'].mean().item()]; ch=[]
    for i in range(it):
        A=rp(ctxs(o1,Q,lin['c'],W)).view(m,W,280,420); X=[]
        for q in range(m):
            J,O=jac(A[q],h[q],lin['c']['sat'][q],G,g*fb); H,gg=normal(J,O,lin['e'][q],lin['o'][q],lin['ok'],h[q],wg,wl); X.append(lsolve(H,gg,[l*float(mu[q]) for l in lams]))
        del A,J,O,H; X=torch.stack(X).view(m,L,G,35)
        if r: n_=X.square().mean(3,keepdim=True).sqrt(); X=X*(r/n_.clamp(min=r))
        R=sims(U[:,None]+X*SC_,M,101+i); s=wsc(R,m).view(m,L,M).mean(2); v,j=s.min(1); ok=v<s0; new=mean_lin(R,am*L*M+j*M,M)
        U=torch.where(ok[:,None,None],U+X[am,j]*SC_,U); s0=torch.where(ok,v,s0); w=lambda a,b:torch.where(ok.view(-1,*[1]*(a.dim()-1)),a,b); lin=dict(e=w(new['e'],lin['e']),o=w(new['o'],lin['o']),ok=lin['ok'],c={k:w(new['c'][k],lin['c'][k]) for k in lin['c']}); mu=torch.where(ok,mu*torch.where(j==0,.5*0+1.,torch.where(j==L-1,1.,1.)),mu*mult)
        gb=R['glob'].view(m,L,M).mean(2); bb=R['bad'].view(m,L,M).mean((0,2)); ch.append(torch.bincount(torch.where(ok,j+1,0*j),minlength=L+1).tolist()); tr.append([round(gb[:,l].log().mean().exp().item(),1) for l in range(L)]); fl.append([round(float(b),2) for b in bb])
    print('   geo global by iteration (per damping)',tr,'\n   falls',fl,'\n   kept (none, damping..)',ch,flush=True); return U
for a in sys.argv[6:]:
    CNT[0]=0; torch.manual_seed(0); t=sync()
    if a=='none': U=torch.zeros(m,G,35,device=D)
    elif a[:3]=='gn:':
        p,*op=a[3:].split(';'); p=[float(v) for v in p.split(',')]; kv={k:float(v) for k,v in (q.split('=') for q in op)}; U=gn(int(p[0]),int(p[1]),p[2],p[3:],**kv)
    elif a[:4]=='old:': U=torch.load(a[4:])['U'].to(D).float()[:,:G]; U=torch.nn.functional.pad(U,(0,0,0,G-U.shape[1])); a='old:'+os.path.basename(a[4:-3])
    t=sync()-t; st=CNT[0]; judge(a,U,t,st)
print('JOB_OK')