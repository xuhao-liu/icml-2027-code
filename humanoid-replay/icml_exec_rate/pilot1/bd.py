"""rate vs executed distortion for step-size rules U, K, KF, W (see PROTOCOL.md)"""
import sys,time,json,numpy as np,torch
from lib import *
D='cuda:0'; B=mdct(D); T=300; n=4096; WF,WT=int(sys.argv[1]),int(sys.argv[2]); sim=Sim(n); fk=sim.e.fk
def prep(f,w,seed): q=windows(f,w,T,seed).to(D); c=q2c(q); qb=c2q(c); ex=sim.run(qb); return dict(c=c,a=fwd(c,B),q=qb,y=body(ex,fk),r=body(qb,fk),ok=~fell(ex,qb),ex=ex)
big=fwd(q2c(windows('train.npz',4096,T,7).to(D)),B)[:,1:6].reshape(-1,N,C)  # entropy-model data, windows not used for tuning
fit,test=prep('train.npz',WF,11),prep('val.npz',WT,12); print('entropy samples',len(big),'fit/test completion',float(fit['ok'].float().mean()),float(test['ok'].float().mean()),'test tracking rms',float(((test['y']-test['r'])[test['ok']][:,50:250]**2).sum(-1).mean()**.5),flush=True)
Z=np.load('resp.npz'); hz=(np.arange(N)+.5)*.5; mid=np.array([np.sqrt(max(a,.5)*b)*.5 for a,b in Z['bands']])
def interp(G): return torch.tensor(np.stack([np.exp(np.interp(np.log(hz),np.log(mid),np.log(np.maximum(G[i],1e-8)))) for i in range(C)],1),device=D,dtype=torch.float32)  # [N,C]
wW=interp(Z['G']); kb=Z['K'].mean(1).copy(); kb[29:31]=14.; kb[32]=kb[34]*2; kb=np.maximum(kb,.05**2); wK=torch.tensor(np.tile(kb,(N,1)),device=D,dtype=torch.float32); wU=torch.ones(N,C,device=D)
def step(arm,th,s=1.,cut=25.):
    w={'U':wU,'K':wK,'W':wW}[arm]; d=th/w.sqrt()
    if arm!='W': d=d.clone(); d[:,29:]*=s; d[torch.tensor(hz>cut,device=D)]=1e6
    return d
def quant(a,d): return torch.sign(a)*torch.floor(a.abs()/d+.4)
def model(d):
    """per-coefficient histogram on the entropy data, smoothed by a discretized Laplace; returns function ints->bits"""
    m=quant(big,d); M=64; h=torch.zeros(N*C,2*M+1,device=D); ix=torch.arange(N*C,device=D).view(1,N,C).expand_as(m); h.index_put_((ix.reshape(-1),(m.clamp(-M,M)+M).long().reshape(-1)),torch.ones(m.numel(),device=D),accumulate=True); mu=m.abs().mean(0).reshape(-1,1); rho=mu/(1+mu); k=torch.arange(-M,M+1,device=D).float().abs()[None]; L=(1-rho)/(1+rho)*rho.clamp(min=1e-6)**k; L=L/L.sum(1,keepdim=True); P=(h+16*L+1e-7)/(h+16*L+1e-7).sum(1,keepdim=True); lb=-torch.log2(P)
    s=((big-m*d)*torch.sign(m)*(m!=0)).sum(0)/(m!=0).sum(0).clamp(min=1); s=s.clamp(-.5*d,.5*d)  # centroid shift
    def bits(x): i=(x.clamp(-M,M)+M).long(); e=2*torch.log2((x.abs()-M).clamp(min=0)+1); return lb[ix[:1].expand(len(x),N,C).reshape(-1),i.reshape(-1)].view(x.shape)+e
    return bits,s
def coded(S,d):
    bits,s=model(d); a=S['a'].clone(); w=len(a); x=a[:,1:6].reshape(-1,N,C); m=quant(x,d); r=bits(m).view(w,5,N,C).sum((1,2,3))/5; a[:,1:6]=(m*d+torch.sign(m)*s).view(w,5,N,C); return c2q(inv(a,B)),r
def evaluate(S,ds):
    Q=[];R=[]
    for d in ds: q,r=coded(S,d); Q.append(q); R.append(r)
    w=len(S['a']); ex=sim.run(torch.cat(Q),S['q'].repeat(len(ds),1,1)); out=[]
    for i,(q,r) in enumerate(zip(Q,R)):
        e=ex[i*w:(i+1)*w]; y=body(e,fk); f=fell(e,S['q']); d2=((y-S['y'])[:,50:250]**2).sum(-1).mean((1,2)); t2=((y-S['r'])[:,50:250]**2).sum(-1).mean((1,2)); k2=((body(q,fk)-S['r'])[:,50:250]**2).sum(-1).mean((1,2)); xy=(e[:,250,:2]-S['ex'][:,250,:2]).norm(dim=-1); out.append(dict(rate=r,d2=d2,t2=t2,k2=k2,fall=f,xy=xy))
    return out
def summ(o,ok): g=ok&~o['fall']; return dict(R=float(o['rate'][ok].mean()),D=100*float(o['d2'][g].mean()**.5),Dmed=100*float(o['d2'][ok].sqrt().median()),track=100*float(o['t2'][g].mean()**.5),kin=100*float(o['k2'][ok].mean()**.5),comp=100*float((~o['fall'][ok]).float().mean()),xy=100*float(o['xy'][g].mean()))
ths={'U':np.geomspace(.03,1.2,9),'K':np.geomspace(.03,1.2,9),'W':np.geomspace(.02,1.,9)}; roots=(.1,.3,1.,3.); cuts=(2.,3.,5.,8.,12.5,25.); t0=time.time(); RES={}
def pick(arm,cs):
    """best (root factor, cut-off) at every theta by fit-set cost log R at equal D: choose on the lower envelope"""
    P=[(th,s,c) for th in ths[arm] for s in roots for c in cs]; O=evaluate(fit,[step(arm,*p) for p in P]); X=[(p,summ(o,fit['ok'])) for p,o in zip(P,O)]; X.sort(key=lambda z:z[1]['R']); keep=[]
    for p,s in X:
        if not keep or s['D']<keep[-1][1]['D']*.985: keep.append((p,s))
    return keep
cfg={}
for nm,arm,cs in (('U','U',(25.,)),('K','K',(25.,)),('KF','K',cuts)):
    k=pick(arm,cs); cfg[nm]=[step(arm,*p) for p,_ in k]; print(nm,'frontier',[(tuple(round(float(v),3) for v in p),round(s['R']),round(s['D'],2)) for p,s in k],round(time.time()-t0),flush=True)
cfg['W']=[step('W',th) for th in ths['W']]
print('test tracking rms of the original cm',100*float(((test['y']-test['r'])[test['ok']][:,50:250]**2).sum(-1).mean()**.5))
for nm,ds in cfg.items():
    O=evaluate(test,ds); RES[nm]=O
    for o in O: print(nm,{k:round(v,2) for k,v in summ(o,test['ok']).items()},flush=True)
torch.save(dict(res={k:[{a:b.cpu() for a,b in o.items()} for o in v] for k,v in RES.items()},ok=test['ok'].cpu()),'bd.pt')
def curve(nm,ix,key='D'):
    P=[]
    for o in RES[nm]:
        g=~o['fall'][ix]; P.append((float(o['rate'][ix].mean()),float((o['d2'][ix][g].mean()**.5 if key=='D' else o['d2'][ix].sqrt().median())*100)))
    P=np.array(sorted(P,key=lambda z:z[1])); return P[:,1],np.log(P[:,0])
def bdr(a,b,ix,key='D'):
    xa,ya=curve(a,ix,key); xb,yb=curve(b,ix,key); lo,hi=max(1.,xa.min(),xb.min()),min(5.,xa.max(),xb.max()); g=np.exp(np.linspace(np.log(lo),np.log(hi),50)); return 100*(np.exp(np.mean(np.interp(g,xa,ya)-np.interp(g,xb,yb)))-1),lo,hi
ok=torch.nonzero(test['ok'])[:,0]; r=torch.Generator().manual_seed(0)
for a,b in (('W','KF'),('W','K'),('W','U'),('KF','U'),('K','U')):
    bt=[bdr(a,b,ok[torch.randint(len(ok),(len(ok),),generator=r).to(D)])[0] for _ in range(300)]; x=bdr(a,b,ok); print(f'BD-rate {a} vs {b}: {x[0]:.1f}% [{np.percentile(bt,2.5):.1f},{np.percentile(bt,97.5):.1f}] on D {x[1]:.2f}-{x[2]:.2f} cm | with median D {bdr(a,b,ok,"med")[0]:.1f}%')
print('JOB_OK',round(time.time()-t0))