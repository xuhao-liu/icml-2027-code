"""how much offline data does the response need? constant matrices (ridge, penalty by 5-fold cross-validation over the training windows only) and networks from n training windows, half from each motion source.
one window = 40 rollouts x 20 executed frames = 800 robot-steps (842 with the skipped first window). usage: fitc.py tag dir1 dir2 seed n1,n2,..(constant) [n,..(network)]"""
import sys,glob; sys.path.insert(0,'/data/private/user8/opensource/icml_exec_rate/pilot26'); from tn import *
tag,d1,d2,seed=sys.argv[1],sys.argv[2],sys.argv[3],int(sys.argv[4]); NC=[int(v) for v in sys.argv[5].split(',')]; NN=[int(v) for v in sys.argv[6].split(',')] if len(sys.argv)>6 else []; need=max(NC+NN)//2+1; rg=torch.Generator().manual_seed(seed); T=[];H=[]
for d in (d1,d2):
    fs=sorted(glob.glob(d+'/*.pt')); fs=[fs[i] for i in torch.randperm(len(fs),generator=rg)]; tr=[];he=[];cnt=0
    for f in fs:
        P=torch.load(f); te=(P[3]//100)%20==7; kp=~te&((P[3]%100==0)|(P[3]>=1000000)); tr.append([x[kp] for x in P]); he.append([x[te] for x in P]); cnt+=int(kp.sum()); del P
        if cnt>=need and sum(len(x[0]) for x in he)>=300: break
    tr=[torch.cat([p[i] for p in tr]) for i in range(4)]; he=[torch.cat([p[i] for p in he]) for i in range(4)]; p=torch.randperm(len(tr[0]),generator=rg)[:need]; T.append([x[p] for x in tr]); H.append([x[:1200] for x in he]); del tr
def bat(P,i): x,e=P[1][i].to(D).float(),P[2][i].to(D).float(); s=x[:,1:].std((1,2)).clamp(min=.05); x=x-x.mean(1,keepdim=True); e=e-e.mean(1,keepdim=True); return P[0][i].to(D).float(),x/s[:,None,None],e/s[:,None,None]
def take(n): return [torch.stack((a[:n//2],b[:n//2]),1).flatten(0,1) for a,b in zip(*T)] # sources alternate
def ev(f):
    o=[]
    for P in H:
        a=b=0.
        for i in torch.arange(len(P[0])).split(200): c,x,e=bat(P,i); a+=float((e-f(c,x)).square().sum()); b+=float(e.square().sum())
        o.append(round(1-a/b,3))
    return o
def gram(P,ix):
    G=torch.zeros(280,280,device=D,dtype=torch.double); C=torch.zeros(280,420,device=D,dtype=torch.double); s=0.
    for i in ix.split(200): _,x,e=bat(P,i); x=x.flatten(0,1).double(); e=e.flatten(0,1).double(); G+=x.T@x; C+=x.T@e; s+=float(e.square().sum())
    return G,C,s
def ridge(P):
    n=len(P[0]); fo=torch.arange(n)//2%5; S=[gram(P,torch.nonzero(fo==j)[:,0]) for j in range(5)]; G=sum(a[0] for a in S); C=sum(a[1] for a in S); I=torch.eye(280,device=D,dtype=torch.double); b=None
    for lam in 10.**np.arange(-3,2.1,.5):
        r=v=0.
        for g,c,s in S: A=torch.linalg.solve(G-g+lam*float(G.diagonal().mean())*I,C-c); r+=s-2*float((A*c).sum())+float((A*(g@A)).sum()); v+=s
        if b is None or r<b[0]: b=(r,lam,1-r/v)
    return torch.linalg.solve(G+b[1]*float(G.diagonal().mean())*I,C).float(),b
A={}
for n in sorted(set(NC+NN)):
    A[n],b=ridge(take(n)); print(f'{tag} constant from {n} windows ({n*842/1e6:.3f}M robot-steps): penalty {b[1]:.3g} cross-validated share {b[2]:.3f} held out by source',ev(lambda c,x:x@A[n]),flush=True)
    if n in NC: torch.save(dict(A=torch.cat((torch.zeros(140,420),A[n].cpu()/30))),f'k{tag}_{n}_{seed}.pt')
for n in NN:
    torch.manual_seed(seed); P=take(n); c=P[0].float(); M=RN(c.shape[1],512).to(D); M.mu[:]=c.mean(0).to(D); M.sd[:]=c.std(0).clamp(min=1e-3).to(D); M.A0.data=A[n].clone(); steps=6000; o=torch.optim.AdamW(M.parameters(),lr=1e-3,weight_decay=.05); sch=torch.optim.lr_scheduler.OneCycleLR(o,2e-3,total_steps=steps,pct_start=.05)
    for k in range(steps):
        C,x,e=bat(P,torch.randint(n,(256,))); l=(e-M.pred(C,x)).square().sum()/e.square().sum(); o.zero_grad(); l.backward(); nn.utils.clip_grad_norm_(M.parameters(),1.); o.step(); sch.step()
        if k%2000==1999:
            M.eval()
            with torch.no_grad(): print(f'{tag} network from {n} windows ({n*842/1e6:.2f}M robot-steps) step {k+1} train {1-float(l):.3f} held out by source',ev(M.pred),flush=True)
            M.train()
    torch.save(dict(net=M.state_dict(),C=c.shape[1],r=512),f'rj{tag}_{n}_{seed}.pt')
print('JOB_OK')
