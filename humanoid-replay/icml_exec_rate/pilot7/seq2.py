"""corrected receding-horizon baseline. usage: seq2.py m T I,N,H,E,mean ..."""
import sys; from ttc2 import *
def seqf(o,Q,I,N,H,E_,mean):
    m,T,_=Q.shape; assert o.n==m*N; G=T//KN+1+(H+LA)//KN+2; U=torch.zeros(m,G,35,device=D); mid=torch.arange(m,device=D).repeat_interleave(N); k=H//KN+1; ke=E_//KN; S=None; zero=torch.zeros(m*N,dtype=torch.long,device=D); no=torch.zeros(m*N,dtype=torch.bool,device=D); ar=torch.arange(m,device=D); on=[]
    pick=lambda K,X,w:dict(qp=K['qp'][w],qv=K['qv'][w],wsa=K['wsa'][w],last=K['last'][w],X=X[w,:E_],C={a:x[w] for a,x in K['C'].items()})
    def mix(g,a,b): f=lambda x,y:torch.where(g.view(-1,*[1]*(x.dim()-1)),x,y); return {z:(f(a[z],b[z]) if z!='C' else {y:f(a['C'][y],b['C'][y]) for y in a['C']}) for z in a}
    for t0 in range(0,T-1,E_):
        b=t0//KN; mu=U[:,b:b+k].clone(); sd=SC_.expand(m,k,35).clone(); best=torch.full((m,),9e9,device=D); Bu=mu.clone(); BS=None
        if t0: sd[:,0]=0.
        def sim(V,H_): F_=V.flatten(0,1); cmd,ref=o.window(Q,mid,zero+t0,H+LA,torch.cat((F_,F_[:,-1:]),1)); return o.run(cmd,ref,H_,S,None if S is None else mid,None if S is None else no,keep=E_)
        for it in range(I):
            V=mu[:,None]+sd[:,None]*torch.randn(m,N,k,35,device=D,generator=o.g); V[:,0]=mu; c,K,X=sim(V,H); j=J(c,V.flatten(0,1),E_).view(m,N); v,i=j.min(1); g=v<best; best=torch.where(g,v,best); Bu=torch.where(g[:,None,None],V[ar,i],Bu); new=pick(K,X,ar*N+i); BS=new if BS is None else mix(g,new,BS); mu,sd=cem(j,V); sd=torch.maximum(sd,.1*SC_)
            if t0: sd[:,0]=0.
        if mean: _,K,X=sim(mu[:,None].expand(-1,N,-1,-1),E_); Bu=mu; BS=pick(K,X,ar*N)
        U[:,b:b+k]=Bu; S={a:x for a,x in BS.items() if a!='X'}; X=BS['X']; ix=(t0+1+torch.arange(E_,device=D)).clamp(max=T-1); on.append((o.pts(X.reshape(-1,36))-o.pts(Q[:,ix].reshape(-1,36))).norm(dim=-1).mean(1).view(m,E_).mean(1))
    return U,100*torch.stack(on,1)
if __name__=='__main__':
    m,T=int(sys.argv[1]),int(sys.argv[2]); Q=real(m,T); t0=time.time(); R=TTC(m*4); G=T//KN+8; res={}
    for a in sys.argv[3:]:
        I,N,H,E_,mean=map(int,a.split(',')); k=max(1,min(m,2048//N)); o=TTC(k*N); O=[];ON=[]
        for b in range(0,m,k): x=Q[b:b+k]; c=len(x); x=torch.cat((x,x[:1].expand(k-c,-1,-1))); u,on=seqf(o,x,I,N,H,E_,mean); O.append(u[:c]); ON.append(on[:c]); torch.cuda.empty_cache()
        U=torch.cat(O); on=torch.cat(ON); er,f=replay(R,Q,torch.nn.functional.pad(U,(0,0,0,max(0,G-U.shape[1])))); st=len(range(0,T-1,E_))*(I*H+(E_ if mean else 0)); B=torch.stack([er[torch.randint(m,(m,),device=D)].mean() for _ in range(500)]); res[a]=dict(err=er.cpu().tolist(),online=on.mean(1).cpu().tolist(),fall=f.cpu().tolist(),steps=st)
        print(f'seq I{I} N{N} H{H} E{E_}{" mean" if mean else ""}: replay error {float(er.mean()):6.2f} cm [{float(B.quantile(.025)):.2f},{float(B.quantile(.975)):.2f}] median {float(er.median()):.2f} | online {float(on.mean()):.2f} | falls {100*float(f.mean()):.1f}% depth {st}  s {time.time()-t0:.0f}',flush=True); del o; torch.cuda.empty_cache()
    json.dump(res,open(f'seq2_{m}_{T}_{time.time():.0f}.json','w')); print('JOB_OK')
