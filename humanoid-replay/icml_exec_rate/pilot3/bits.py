"""restart information: how many bits does the body's state at time t reveal about whether the rollout was restarted from the reference tau seconds earlier? classifier lower bound, clip-disjoint test"""
import sys,time,json,numpy as np,torch,torch.nn as nn
sys.path.insert(0,'/data/private/user8/opensource/icml_exec_rate/pilot1')
from lib import *
D='cuda:0'; TAU=[0,12,25,50,75,100,150,200,300]; T=800; n=2048; torch.manual_seed(0)
q=windows('train.npz',2048,T,5).to(D); W=len(q); e=E.Env(n,D,motions='val.npz',lim=2); e.train=False; fk=e.fk; e.M=Mot(q[:W],fk,D); print('windows',W,flush=True)
g=torch.Generator(device=D).manual_seed(1); ids=torch.arange(n,device=D); mid=ids%W; probe=torch.tensor([500,600,700],device=D)
def feat():
    """state relative to the reference in the heading frame: joint errors, height, tilt, yaw error, velocities, last action; plus the reference pose and velocity"""
    k=e.at(0); r=e.M.q[k]; A=q2m(e.qp[:,3:7]); R=q2m(r[:,3:7]); a,b,c_=rpy(A); a0,b0,c0=rpy(R); dy=torch.atan2(torch.sin(c_-c0),torch.cos(c_-c0)); co,si=torch.cos(c0),torch.sin(c0); h=lambda v:torch.stack((co*v[:,0]+si*v[:,1],-si*v[:,0]+co*v[:,1],v[:,2]),-1); rv=e.M.v[k]
    return torch.cat((e.qp[:,7:]-r[:,7:],(e.qp[:,2]-r[:,2])[:,None],torch.stack((a-a0,b-b0,dy),-1),h(e.qv[:,:3])-h(rv[:,:3]),e.qv[:,3:],e.last,r[:,7:],e.M.dq[k],h(rv[:,:3]),rv[:,3:],r[:,2:3],a0[:,None],b0[:,None]),-1)
@torch.no_grad()
def roll(start,stops):
    e.reset(ids,start.clone(),mid); e.qp[:,7:]+=1e-4*torch.randn(n,29,device=D,generator=g); O={}; s0=int(start[0])
    for t in range(s0,max(stops)+1):
        e.sense()
        if t in stops: O[t]=torch.nan_to_num(feat()).clamp(-50,50).clone()
        if t%50==0: torch.cuda.empty_cache()
        e.physics(e.net(e.base(),e.C)); e.t+=1
    return O
t0=time.time(); P=probe.tolist(); one=torch.ones(n,dtype=torch.long,device=D); S=[roll(one,P) for _ in range(2)]; print('sequential done',round(time.time()-t0),flush=True)
Rs={tau:{p:roll(one*(p-tau),[p])[p] for p in P} for tau in TAU}; print('restarts done',round(time.time()-t0),flush=True)
tr=torch.arange(W,device=D)<int(W*.75); OUT=[]
def mi(pos,neg):
    """bits: 1 - test cross-entropy/ln2 of a classifier told the reference and the state; early stopping on part of the training clips"""
    X=torch.cat([*pos,*neg]); y=torch.cat([torch.ones(len(pos)*W),torch.zeros(len(neg)*W)]).to(D); c=torch.arange(W,device=D).repeat(len(pos)+len(neg)); a=tr[c]&(c%8!=0); v=tr[c]&(c%8==0); te=~tr[c]; mu,sd=X[a].mean(0),X[a].std(0)+1e-3; X=((X-mu)/sd).clamp(-8,8); net=nn.Sequential(nn.Linear(X.shape[1],512),nn.SiLU(),nn.Dropout(.3),nn.Linear(512,256),nn.SiLU(),nn.Dropout(.3),nn.Linear(256,1)).to(D); o=torch.optim.AdamW(net.parameters(),3e-4,weight_decay=.1); I=torch.nonzero(a)[:,0]; L_=nn.functional.binary_cross_entropy_with_logits; best=(9,None)
    for ep in range(60):
        net.train()
        for b in I[torch.randperm(len(I),device=D)].split(256): l=L_(net(X[b])[:,0],y[b]); o.zero_grad(); l.backward(); o.step()
        net.eval()
        with torch.no_grad(): lv=float(L_(net(X[v])[:,0],y[v]))
        if lv<best[0]:
            with torch.no_grad(): p=net(X[te])[:,0]; best=(lv,p.clone())
    p=best[1]; b=1-nn.functional.binary_cross_entropy_with_logits(p,y[te],reduction='none')/np.log(2); m=torch.stack([b[c[te]==k].mean() for k in torch.unique(c[te])]); bs=[float(m[torch.randint(len(m),(len(m),),device=D)].mean()) for _ in range(500)]; return float(b.mean()),np.percentile(bs,2.5),np.percentile(bs,97.5),float(((p>0).float()==y[te]).float().mean())
print('tau s | restart information, bits [95%] | accuracy'); r=mi([S[1][p] for p in P],[S[0][p] for p in P]); print(f'two sequential runs (null) {r[0]:.4f} [{r[1]:.4f},{r[2]:.4f}] acc {r[3]:.3f}',flush=True)
for tau in TAU: r=mi([Rs[tau][p] for p in P],[S[0][p] for p in P]); OUT.append((tau*.02,*r)); print(f'{tau*.02:5.2f} | {r[0]:.4f} [{r[1]:.4f},{r[2]:.4f}] | {r[3]:.3f}',flush=True)
json.dump(OUT,open('bits.json','w')); print('JOB_OK')