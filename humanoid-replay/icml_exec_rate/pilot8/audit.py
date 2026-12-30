"""why does a replay of the optimized command miss its own online error? usage: audit.py first m T I,mean ...
The policy reads LA future reference frames, so the last steps before a window border saw knot b+1 of the OLD plan, and the next window then changed that knot.
fr=1: only the knot at the border is kept (all runs so far). fr=2: every knot the policy has already read is kept."""
import sys,time; sys.path.insert(0,'/data/private/user8/opensource/icml_exec_rate/pilot7'); from ttc4 import *
def seqf(o,Q,I,N,H,E_,mean,fr,reset=False):
    m,T,_=Q.shape; assert o.n==m*N; G=T//KN+1+(H+LA)//KN+2; U=torch.zeros(m,G,35,device=D); mid=torch.arange(m,device=D).repeat_interleave(N); k=H//KN+1; S=None; idx=None; zero=torch.zeros(m*N,dtype=torch.long,device=D); ar=torch.arange(m,device=D); no=torch.zeros(m*N,dtype=torch.bool,device=D); XX=[]
    def cp(K,w): return dict(qp=K['qp'][w],qv=K['qv'][w],wsa=K['wsa'][w],last=K['last'][w],C={a:x[w] for a,x in K['C'].items()})
    for t0 in range(0,T-1,E_):
        b=t0//KN; mu=U[:,b:b+k].clone(); sd=SC_.expand(m,k,35).clone(); best=torch.full((m,),9e9,device=D); Bu=mu.clone()
        if t0: sd[:,:fr]=0.
        def sim(V,H_): F_=V.flatten(0,1); cmd,ref=o.window(Q,mid,zero+t0,H+LA,torch.cat((F_,F_[:,-1:]),1)); return o.run(cmd,ref,H_,S,idx,None if S is None else no,keep=E_),F_
        for it in range(I):
            V=mu[:,None]+sd[:,None]*torch.randn(m,N,k,35,device=D,generator=o.g); V[:,0]=mu; (c,K,X),F_=sim(V,H); j=J(c,F_,E_).view(m,N); v,i=j.min(1); g=v<best; best=torch.where(g,v,best); Bu=torch.where(g[:,None,None],V[ar,i],Bu); mu,sd=cem(j,V); sd=torch.maximum(sd,.1*SC_)
            if t0: sd[:,:fr]=0.
        if not mean: mu=Bu
        (c,K,X),_=sim(mu[:,None].expand(-1,N,-1,-1),E_); w=ar*N; U[:,b:b+k]=mu; S=cp(K,w); idx=mid;
        if reset and t0+E_<T: S['qp']=S['qp'].clone(); S['qp'][:,:2]=Q[ar,t0+E_,:2]
        XX.append(X[w,:E_].clone())
    return U,torch.cat(XX,1)
def rp(o,Q,U,R,nz,X0):
    """error of a replay from the start, and distance to the online run"""
    m,T,_=Q.shape; mid=torch.arange(m,device=D).repeat_interleave(R); assert o.n==m*R; cmd,ref=o.window(Q,mid,torch.zeros_like(mid),T+LA,U[mid]); H=T-1; _,_,X=o.run(cmd,ref,H,noise=nz); L_=min(H,X0.shape[1]); P=lambda q:o.pts(q.reshape(-1,36)); e=0;d=[];on=0;c=0
    for t in range(0,L_,4): p=P(X[:,t]); r=P(ref[:,t+1]); x0=P(X0[:,t])[mid]; e+=(p-r).norm(dim=-1).mean(); on+=(x0-r).norm(dim=-1).mean(); d.append((p-x0).norm(dim=-1).mean()); c+=1
    d=100*torch.stack(d); q=len(d)//4; return 100*float(e/c),100*float(on/c),[round(float(d[i*q:(i+1)*q].mean()),2) for i in range(4)]
if __name__=='__main__':
    first,m,T=map(int,sys.argv[1:4]); Q=real(first+m,T)[first:]; m=len(Q); o=TTC(m*80); r=TTC(m*8); t0=time.time()
    for a in sys.argv[4:]:
        I,mean=map(int,a.split(','))
        for fr in (1,2):
            U,X0=seqf(o,Q,I,80,40,20,mean,fr)
            for nz in (0.,1e-5,1e-3): e,on,d=rp(r,Q,U,8,nz,X0); print(f'I{I} {"mean" if mean else "best"} kept knots {fr} start noise {nz:g}: online {on:5.2f} replay {e:5.2f} cm | distance to the online run by quarter {d}  s {time.time()-t0:.0f}',flush=True)
    print('JOB_OK')