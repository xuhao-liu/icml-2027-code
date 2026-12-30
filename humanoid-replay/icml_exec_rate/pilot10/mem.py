"""how many bits about each start coordinate are still in the state n steps later. All coordinates get independent Gaussian noise at once; the noise of each one is then predicted from the later state (ridge, 5 folds).
bits = 1/2 log2(1/(1-R2)), a lower bound on the mutual information for Gaussian starts. The rerun noise of the simulator is the channel noise that keeps it finite. usage: mem.py first clips copies out"""
from p10 import *
NM=['x','y','z','roll','pitch','yaw']+[f'j{i}' for i in range(29)]+['vx','vy','vz','wx','wy','wz']+[f'dj{i}' for i in range(29)]
SD=torch.tensor([.02,.02,.005,.03,.03,.03]+[.03]*29+[.1,.1,.05,.2,.2,.2]+[.3]*29,device=D); AT=[0,5,10,25,50,100,150,200]
def feat(X,V,q0): dq=qmul(torch.cat((q0[:,3:4],-q0[:,4:7]),1),X[:,3:7]); dq=dq*torch.sign(dq[:,:1]+1e-9); return torch.cat((X[:,:3]-q0[:,:3],2*dq[:,1:],X[:,7:]-q0[:,7:],V),1)
def r2(F,Y,k=5):
    """held-out R2 of ridge from F [n,p] to Y [n,d]"""
    n=len(F); p=torch.randperm(n,device=D); F=(F-F.mean(0))/(F.std(0)+1e-9); Y=(Y-Y.mean(0))/(Y.std(0)+1e-9); best=torch.full((Y.shape[1],),-9.,device=D)
    for lam in (1.,10.,100.):
        P=torch.zeros_like(Y)
        for j in range(k): te=p[j::k]; tr=torch.ones(n,dtype=torch.bool,device=D); tr[te]=False; A,B=F[tr],Y[tr]; P[te]=F[te]@torch.linalg.solve(A.T@A+lam*torch.eye(A.shape[1],device=D),A.T@B)
        best=torch.maximum(best,1-(P-Y).square().mean(0)/Y.square().mean(0))
    return best.clamp(0,.9999)
if __name__=='__main__':
    first,m,R=map(int,sys.argv[1:4]); Q=fresh(first,m,1000); m=len(Q); T0s=(200,500,800); H=200; o1=TTC(m); mid=torch.arange(m,device=D); z=torch.zeros(m,dtype=torch.long,device=D); K0=torch.zeros(m,2,35,device=D); S=None; St={}
    for t0 in range(0,max(T0s),50): cmd,ref=o1.window(Q,mid,z+t0,50+LA,K0); _,S,_=o1.run(cmd,ref,50,S,None if S is None else mid,None if S is None else z.bool(),keep=50); St[t0+50]=S
    del o1; torch.cuda.empty_cache(); o=TTC(m*R); w=mid.repeat_interleave(R); B={a:[] for a in AT}
    for t0 in T0s:
        S=St[t0]; e=torch.randn(m*R,70,device=D,generator=o.g)*SD; qp=S['qp'][w].clone(); q0=qp.clone(); qp[:,:3]+=e[:,:3]; qp[:,3:7]=qmul(qp[:,3:7],expq(e[:,3:6])); qp[:,7:]+=e[:,6:35]; V0=dict(qp=qp,qv=S['qv'][w]+e[:,35:],wsa=S['wsa'][w],last=S['last'][w],C={a:x[w] for a,x in S['C'].items()}); cur=V0; ids=torch.arange(m*R,device=D); at=0; no=torch.zeros(m*R,dtype=torch.bool,device=D)
        for a in AT:
            if a>at: n=a-at; cmd,ref=o.window(Q,w,torch.zeros(m*R,dtype=torch.long,device=D)+t0+at,n+LA,torch.zeros(m*R,(n+LA)//KN+2,35,device=D)) if (t0+at)%KN==0 else (None,None)
            if a>at:
                if cmd is None: ix=(t0+at+torch.arange(n+LA,device=D)).clamp(max=999); ref=Q[w[:,None],ix]; cmd=ref
                _,cur,_=o.run(cmd,ref,n,cur,ids,no,keep=n); at=a
            F=feat(cur['qp'],cur['qv'],cur['qp'].view(m,R,36)[:,0].repeat_interleave(R,0)); r=torch.stack([r2(F[i*R:(i+1)*R],e[i*R:(i+1)*R]) for i in range(m)]); B[a].append(.5*torch.log2(1/(1-r)))
    G={'x,y':[0,1],'z':[2],'roll,pitch':[3,4],'yaw':[5],'joints':list(range(6,35)),'root velocity':list(range(35,41)),'joint velocity':list(range(41,70))}; print(f'{m} clips x {len(T0s)} starts x {R} copies; mean bits per coordinate still readable'); print('steps after start '+' '.join(f'{a:6d}' for a in AT)); out={}
    for g,ix in G.items(): v=[torch.cat(B[a])[:,ix].mean(1) for a in AT]; out[g]=[x.cpu().tolist() for x in v]; print(f'{g:18s}'+' '.join(f'{float(x.mean()):6.2f}' for x in v),flush=True)
    json.dump(dict(at=AT,groups=out),open(sys.argv[4]+'.json','w')); print('JOB_OK')