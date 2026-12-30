"""time-parallel rollout of a frozen tracker: sequential replicas, stitched segments with burn-in, repeated passes (see PROTOCOL.md)"""
import sys,time,json,numpy as np,torch
sys.path.insert(0,'/data/private/user8/opensource/icml_exec_rate/pilot1')
from lib import *
D='cuda:0'; T=1500; S=100; K=T//S; W=int(sys.argv[1]); n=W*K; np.set_printoptions(precision=3,suppress=True,linewidth=220)
def clips(W):
    O=[];src=[]
    for f in ('val.npz','ht640.npz','train.npz'):
        z=np.load(L+f); m=z['n']; s=np.cumsum(m)-m; q=z['q']
        for i in np.flatnonzero(m>=T+5):
            x=q[s[i]:s[i]+T]; w,X,y,Z=x[:,3:7].T
            if np.abs(2*(w*y-X*Z)).max()<np.sin(np.pi/3): O.append(x); src.append(f)
            if len(O)==W: return torch.tensor(np.stack(O).astype('f')),src
    raise SystemExit(f'only {len(O)} clips')
q,src=clips(W); q=q.to(D); e=E.Env(n,D,motions='val.npz',lim=2); fk=e.fk; e.train=False; e.M=Mot(q,fk,D); print('clips',W,{f:src.count(f) for f in set(src)},'worlds',n,flush=True)
ids=torch.arange(n,device=D); g=torch.Generator(device=D).manual_seed(0)
def grab(): return dict(qp=e.qp.clone(),qv=e.qv.clone(),wsa=e.wsa.clone(),last=e.last.clone(),C={k:v.clone() for k,v in e.C.items()})
def put(s,ix,src): # copy state src rows into worlds ix
    e.qp[ix]=s['qp'][src]; e.qv[ix]=s['qv'][src]; e.wsa[ix]=s['wsa'][src]; e.last[ix]=s['last'][src]
    for k in e.C: e.C[k][ix]=s['C'][k][src]
@torch.no_grad()
def go(mid,start,rec0,R,noise=1e-4,init=None):
    """start worlds at frame start (reference state, empty memory, or init=(state,worlds,rows)); record executed states of frames rec0..rec0+R-1; returns [n,R,36], state at frame rec0+R-1"""
    e.reset(ids,start.clone(),mid); e.qp[:,7:]+=noise*torch.randn(n,29,device=D,generator=g)
    if init is not None: put(*init)
    O=torch.empty(n,R,36,device=D); H=int((rec0+R-1-start).max()); end=None; frz=None
    for j in range(H+1):
        r=e.t-rec0; w=(r>=0)&(r<R); k=torch.nonzero(w)[:,0]; O[k,r[k]]=torch.nan_to_num(e.qp[k],nan=0.,posinf=0.,neginf=0.)
        fin=r==R-1
        if fin.any():
            if end is None: end=grab()
            else:
                i=torch.nonzero(fin)[:,0]
                for a in('qp','qv','wsa','last'): end[a][i]=getattr(e,a)[i]
                for a in e.C: end['C'][a][i]=e.C[a][i]
        if j==H: break
        if j%50==0: torch.cuda.empty_cache()
        e.sense(); a=e.net(e.base(),e.C); e.physics(a); e.t+=1
    return O,end
def Y(x): return torch.cat([body(a,fk) for a in x.split(256)])
mid=torch.arange(W,device=D).repeat_interleave(K); seg=torch.arange(K,device=D).repeat(W); one=torch.ones(n,dtype=torch.long,device=D)
t0=time.time(); A,_=go(mid,one,one,T-1); torch.cuda.synchronize(); tseq=time.time()-t0; A=torch.cat((q[mid][:,:1],A),1); print('sequential 30 s, seconds',round(tseq,1),flush=True)
fa=torch.stack([fell(A[mid==i],q[i:i+1].expand(K,-1,-1)) for i in range(W)]); comp=1-fa.float().mean(1); ok=(~fa).all(1); okw=torch.nonzero(ok)[:,0]; print('replica completion',round(float(comp.mean()),3),'clips completed by all',K,'replicas:',len(okw),'mixed clips',int(((comp>0)&(comp<1)).sum()))
YA=torch.stack([Y(A[mid==i]) for i in range(W)]); ref=Y(q)  # [W,K,T,14,3]
xyA=torch.stack([A[mid==i][:,:,:2] for i in range(W)])
def ms(a,b): return ((a-b)**2).sum(-1).mean(-1)
F0=200
pairs=[(0,1),(2,3),(4,5),(6,7),(8,9),(10,11),(12,13)]
floor=torch.stack([ms(YA[:,a],YA[:,b]) for a,b in pairs]).mean(0) # [W,T]
print('floor cm by second (completed clips)',100*np.sqrt(floor[okw].mean(0).view(-1,50).mean(1).cpu().numpy())); fl=floor[okw][:,F0:].mean(1)
print('tracking error cm',100*float(ms(YA[okw][:,0],ref[okw])[:,F0:].mean()**.5))
def ks(a,b): a,b=a.flatten().sort().values,b.flatten().sort().values; z=torch.cat((a,b)); return float((torch.searchsorted(a,z,right=True)/len(a)-torch.searchsorted(b,z,right=True)/len(b)).abs().max())
def feats(y,x,xy): sp=(x[:,1:,7:]-x[:,:-1,7:]).pow(2).mean(-1).sqrt()*50; inc=torch.stack([(xy[:,(k+1)*S-1]-xy[:,k*S]).norm(dim=-1) for k in range(K)],1); return dict(track=ms(y,ref[okw])[:,F0:].sqrt(),speed=sp[:,F0:],foot=y[:,F0:,[3,6],2],travel=inc[:,2:])
fA=[feats(YA[okw][:,r],torch.stack([A[mid==i][r] for i in okw.tolist()]),xyA[okw][:,r]) for r in range(6)]
base={k:np.mean([ks(fA[a][k],fA[b][k]) for a,b in ((0,1),(2,3),(4,5))]) for k in fA[0]}; print('KS between two sequential runs',{k:round(v,4) for k,v in base.items()})
incA=torch.stack([xyA[:,:,(k+1)*S-1]-xyA[:,:,k*S] for k in range(K)],2); finc=torch.stack([(incA[:,a]-incA[:,b]).norm(dim=-1).pow(2) for a,b in pairs]).mean(0)[okw][:,2:].mean()**.5
OUT=[]
def report(nm,O,end,depth):
    x=O[:,:S].reshape(W,T,36); y=Y(x); dist=torch.stack([ms(y,YA[:,r]) for r in range(6)]).mean(0); ex=dist[okw][:,F0:].mean(1); bt=[]
    for _ in range(500): i=torch.randint(len(okw),(len(okw),),device=D,generator=g); bt.append(float((ex[i].mean()/fl[i].mean())**.5))
    f=fell(O[:,:S],q[mid].view(n,T,36).gather(1,(seg[:,None]*S+torch.arange(S,device=D)[None])[...,None].expand(-1,-1,36))).view(W,K).any(1); ye=Y(O).view(W,K,S+1,14,3); jump=ms(ye[:,:-1,S],ye[:,1:,0])[okw]; nat=ms(y[okw][:,1:],y[okw][:,:-1])[:,F0:].mean(); xyO=O[...,:2].view(W,K,S+1,2); inc=xyO[:,:,S-1]-xyO[:,:,0]; dinc=torch.stack([(inc-incA[:,r]).norm(dim=-1).pow(2) for r in range(6)]).mean(0)[okw][:,2:].mean()**.5
    xy=(xyO[:,:,:S]).reshape(W,T,2); fs=feats(y[okw],x[okw],xy[okw]); k={a:round(np.mean([ks(fs[a],fA[r][a]) for r in range(6)]),4) for a in fs}
    agree=np.mean([float((f==fa[:,r]).float().mean()) for r in range(K)]); ag0=np.mean([float((fa[:,a]==fa[:,b]).float().mean()) for a,b in pairs])
    r=dict(nm=nm,excess=round(float((ex.mean()/fl.mean())**.5),3),ci=[round(float(np.percentile(bt,p)),3) for p in(2.5,97.5)],median=round(float((ex.median()/fl.median())**.5),3),seam=round(float((jump.mean()/fl.mean())**.5),3),seam_vs_step=round(float((jump.mean()/nat)**.5),2),travel=round(float(dinc/finc),3),ks=k,comp=round(1-float(f.float().mean()),3),agree=round(100*agree,1),agree_seq=round(100*ag0,1),depth=round(T/depth,1)); OUT.append(r); print(r,flush=True); return ex
for tau in (0,12,25,50,100,150,200):
    st=(seg*S-tau).clamp(min=1); rec=(seg*S); rec=torch.where(seg==0,one*0,rec); t0=time.time(); O,end=go(mid,st,rec,S+1); torch.cuda.synchronize(); dt=time.time()-t0; O[seg==0,0]=q[:,0]; report(f'burn {tau*.02:.2f}s',O,end,tau+S); print('   seconds',round(dt,1),'speedup',round(tseq/dt,1))
print('repeated passes: every segment restarts from the end state of the segment before it in the previous pass')
st=(seg*S).clamp(min=1); O,end=go(mid,st,seg*S,S+1); O[seg==0,0]=q[:,0]; report('pass 0',O,end,S)
for p in range(1,8):
    i=torch.nonzero(seg>0)[:,0]; O,end=go(mid,st,seg*S,S+1,init=(end,i,i-1)); O[seg==0,0]=q[:,0]; report(f'pass {p}',O,end,(p+1)*S)
json.dump(dict(rows=OUT,ks_seq=base,tseq=tseq),open('par.json','w')); print('JOB_OK')