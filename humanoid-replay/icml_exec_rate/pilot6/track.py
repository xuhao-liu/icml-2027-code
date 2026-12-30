"""track every arm in 3 worlds and score claims P and E of PROTOCOL.md. usage: track.py g1.npz tag"""
import sys,json,time,numpy as np,torch
sys.path.insert(0,'/data/private/user8/opensource/icml_exec_rate/pilot1'); from lib import *
D='cuda:0'; z=np.load(sys.argv[1]); tag=sys.argv[2]; Q=z['Q']; names=[str(n) for n in z['names']]; jobs=z['jobs']; A,m,T,_=Q.shape; pr=torch.tensor(jobs[:,0]); ok=np.isfinite(Q).all((0,2,3)); print('noises',m,'usable in every arm',int(ok.sum()),'frames',T,flush=True); Q=Q[:,ok]; pr=pr[torch.tensor(ok)]; m=Q.shape[1]
n=min(2048,m); e=E.Env(n,D,motions='val.npz',lim=2); e.train=False; M=3
@torch.no_grad()
def roll(q,seed):
    """q [w,T,36] cpu -> executed states, worst ratio of height/tilt error to the fall limit, fall time (frames, T if none)"""
    X=[];S=[];F_=[]
    for b in range(0,len(q),n):
        x=torch.tensor(q[b:b+n]).to(D); k=len(x); x=torch.cat((x,x[:1].expand(n-k,-1,-1))); ids=torch.arange(n,device=D); torch.cuda.empty_cache(); e.M=Mot(x,e.fk,D); e.reset(ids,torch.ones(n,dtype=torch.long,device=D),ids); g=torch.Generator(device=D).manual_seed(seed+b); e.qp[:,7:]+=.01*torch.randn(n,29,device=D,generator=g); O=x.clone(); O[:,1]=e.qp; w=torch.zeros(n,device=D); ft=torch.full((n,),T,device=D)
        for t in range(1,T-1):
            if t%50==0: torch.cuda.empty_cache()
            e.sense(); a=e.net(e.base(),e.C); e.physics(a); e.t+=1; p=torch.nan_to_num(e.qp); O[:,t+1]=p; r=x[:,t+1]; d=torch.maximum((p[:,2]-r[:,2]).abs()/.25,torch.acos((q2m(p[:,3:7])[:,2]*q2m(r[:,3:7])[:,2]).sum(-1).clamp(-1,1))); d=torch.where(torch.isfinite(e.qp).all(1),d,torch.full_like(d,9.)); new=(d>=1)&(ft==T); ft[new]=t; w=torch.where(ft<t,w,torch.maximum(w,d))
        X.append(O[:k].cpu()); S.append(w[:k].cpu()); F_.append(ft[:k].cpu())
    return torch.cat(X),torch.cat(S),torch.cat(F_)
t0=time.time(); EX,SC,FT={},{},{}
for i,nm in enumerate(names+['again']):
    q=Q[0 if nm=='again' else i]; r=[roll(q,100*(w+1)+(7777 if nm=='again' else 0)) for w in range(M)]; EX[nm]=r[0][0]; SC[nm]=torch.stack([x[1] for x in r],1); FT[nm]=torch.stack([x[2] for x in r],1); 
    if nm=='full': EX['full2']=r[1][0]
    print(nm,f'fall rate {100*float((FT[nm]<T).float().mean()):.1f}% clips failed {100*float(((FT[nm]<T).sum(1)>=2).float().mean()):.1f}%  s {time.time()-t0:.0f}',flush=True)
lab=((FT['full']<T).sum(1)>=2).float(); fk=e.fk
def auc(s,y): r=torch.argsort(torch.argsort(s)).double()+1; P=y.sum(); N=len(y)-P; return float((r[y>0].sum()-P*(P+1)/2)/(P*N))
def fit(X_,y,folds=5):
    """prompt-grouped cross-fitted logistic regression -> held-out probabilities"""
    X_=X_.double(); y=y.double(); p=torch.zeros(len(y),dtype=torch.double); g=torch.tensor(np.random.default_rng(0).permutation(int(pr.max())+1)%folds)[pr]
    for f in range(folds):
        a=g!=f; mu,sd=X_[a].mean(0),X_[a].std(0).clamp(min=1e-6); U=torch.cat(((X_-mu)/sd,torch.ones(len(X_),1,dtype=torch.double)),1); w=torch.zeros(U.shape[1],dtype=torch.double); L=torch.eye(len(w),dtype=torch.double)*1.; L[-1,-1]=1e-6
        for _ in range(50): q=torch.sigmoid(U[a]@w); H_=(U[a]*(q*(1-q))[:,None]).T@U[a]+L; w-=torch.linalg.solve(H_,U[a].T@(q-y[a])+L@w)
        p[~a]=torch.sigmoid(U[~a]@w)
    return p.clamp(1e-4,1-1e-4)
def info(p,y): y=y.double(); b=y.mean(); H=-(b*b.log2()+(1-b)*(1-b).log2()); ce=-(y*p.log2()+(1-y)*(1-p).log2()).mean(); return float((H-ce)/H)
def kin(q):
    q=torch.tensor(q).to(D); b=body(q,fk); R=q2m(q[...,3:7]); v=(q[:,1:]-q[:,:-1])*50; vb=(b[:,1:]-b[:,:-1])*50; ab=(vb[:,1:]-vb[:,:-1])*50; f=[q[...,2].amin(1),q[...,2].amax(1),R[...,2,2].amin(1),v[...,:2].norm(dim=-1).amax(1),v[...,2].abs().amax(1),v[...,7:].abs().amax((1,2)),v[...,7:].square().mean((1,2)).sqrt(),ab.norm(dim=-1).amax((1,2)).log(),ab.norm(dim=-1).mean((1,2)).log(),b[...,2].amin((1,2)),b[...,2].amin(2).amax(1),(b[:,:,0]-b[:,:,1]).norm(dim=-1).amax(1)]; return torch.stack(f,1).cpu()
def boot(f,B=300):
    u=pr.unique(); G=[torch.nonzero(pr==k)[:,0] for k in u]; r=np.random.default_rng(1); v=[f(torch.cat([G[j] for j in r.integers(0,len(G),len(G))])) for _ in range(B)]; return np.nanpercentile(v,[2.5,97.5])
call=lambda nm:50 if nm=='full' else (round(50*float(nm[4:])) if nm[:4]=='exit' else (int(nm[3:]) if nm[:3]=='few' else 50))
def dist(a,b,w): a,b=a[w].to(D),b[w].to(D); return 100*float((body(a,fk)-body(b,fk)).square().sum(-1).mean().sqrt())
print(f'label: clips failed {100*float(lab.mean()):.1f}% | recheck with new noises: AUROC {auc(SC["again"].mean(1),lab):.3f} info {info(fit(SC["again"].mean(1)[:,None].log().clamp(-6,3),lab),lab):.3f}'); surv=(FT['full']>=T).all(1); fl=dist(EX['full'],EX['full2'],surv); res={}
print(f'floor (two executions of the full sample) {fl:.2f} cm over {int(surv.sum())} clips\narm      calls | falls % | physics preview AUROC [95%] info | kinematic AUROC info | both AUROC | reference distance cm | execution distance cm (x floor)')
for i,nm in enumerate(names):
    s=SC[nm].mean(1).log().clamp(-6,3)[:,None]; K=kin(Q[i]); a=auc(s[:,0],lab); ci=boot(lambda ix:auc(s[ix,0],lab[ix])); pk=fit(K,lab); pb=fit(torch.cat((K,s),1),lab); w=surv&(FT[nm]>=T).all(1); rd=dist(torch.tensor(Q[i]),torch.tensor(Q[0]),w); xd=dist(EX[nm],EX['full'] if nm!='full' else EX['full2'],w); res[nm]=dict(calls=call(nm),falls=float((FT[nm]<T).float().mean()),auc=a,ci=list(ci),info=info(fit(s,lab),lab),kin_auc=auc(pk,lab),kin_info=info(pk,lab),both=auc(pb,lab),ref=rd,ex=xd); r=res[nm]
    print(f'{nm:8s} {r["calls"]:4d}  | {100*r["falls"]:5.1f}  | {a:.3f} [{ci[0]:.3f},{ci[1]:.3f}] {r["info"]:.3f} | {r["kin_auc"]:.3f} {r["kin_info"]:.3f} | {r["both"]:.3f} | {rd:5.2f} | {xd:5.2f} ({xd/fl:.2f})',flush=True)
json.dump(dict(floor=fl,label=float(lab.mean()),arms=res),open(f'track_{tag}.json','w')); np.savez(f'track_{tag}.npz',lab=lab.numpy(),prompt=pr.numpy(),**{'S_'+k:v.numpy() for k,v in SC.items()},**{'F_'+k:v.numpy() for k,v in FT.items()}); print('JOB_OK')