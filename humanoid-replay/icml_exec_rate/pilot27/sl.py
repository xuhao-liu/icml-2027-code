"""receding-horizon command search with one measured error trajectory per pass: roll the present plan once, take a damped step of the learned response from its error, try it, go on.
Same horizon, executed part and frozen knots as the sequential sampling search (seqf); robot-steps per window = 40 (1 + passes x dampings)."""
from rj import *
def err(o,X,ref,h):
    i=torch.tensor(SUB,device=D); n=len(X); e=(o.pts(X[:,i].reshape(-1,36))-o.pts(ref[:,i+1].reshape(-1,36))).view(n,10,14,3).clamp(-1,1); hx,hy=h[:,0].view(-1,1,1),h[:,1].view(-1,1,1)
    return torch.stack((hx*e[...,0]+hy*e[...,1],-hy*e[...,0]+hx*e[...,1],e[...,2]),-1).reshape(n,420)*WV.sqrt()
def tr_step(M,g,r,lmin):
    """damped step whose rms size is at most r units: the damping is raised where needed. M [m,d,d], g [m,d]"""
    l,Vv=torch.linalg.eigh(M); a=(Vv.transpose(1,2)@g[:,:,None])[:,:,0]; l=l.clamp(min=0); d=g.shape[1]; lo=torch.full((len(g),),float(np.log(lmin)),device=D); hi=torch.full_like(lo,float(np.log(1e3))); n_=lambda t:((a/(l+t.exp()[:,None])).square().sum(1)/d).sqrt(); ok=n_(lo)<=r
    for _ in range(40): md=(lo+hi)/2; big=n_(md)>r; lo=torch.where(big,md,lo); hi=torch.where(big,hi,md)
    t=torch.where(ok,torch.full_like(hi,float(np.log(lmin))),hi); return -(Vv@(a/(l+t.exp()[:,None]))[:,:,None])[:,:,0]
def sl(o1,oL,Q,rp,p,lams,hold=1.,H=40,E_=20,fr=2,gain=1.,out=None,lmin=0.):
    m,T,_=Q.shape; L=len(lams); k=H//KN+1; G=T//KN+1+(H+LA)//KN+2; U=torch.zeros(m,G,35,device=D); ar=torch.arange(m,device=D); aL=ar.repeat_interleave(L); S=None; XX=[]; acc=[]
    cp=lambda K,w:dict(qp=K['qp'][w],qv=K['qv'][w],wsa=K['wsa'][w],last=K['last'][w],C={a:x[w] for a,x in K['C'].items()}); cat=lambda A,B:{q:(torch.cat((A[q],B[q])) if q!='C' else {a:torch.cat((A['C'][a],B['C'][a])) for a in A['C']}) for q in A}
    def sim(o,mid,V,t0):
        cmd,ref=o.window(Q,mid,torch.full_like(mid,t0),H+LA,torch.cat((V,V[:,-1:]),1)); Sx=None if S is None else dict(S); c,K,X=o.run(cmd,ref,H,Sx,None if S is None else mid,None if S is None else torch.zeros_like(mid,dtype=torch.bool),keep=E_); return J(c,V,E_),K,X,err(o,X,ref,head(Q[mid,t0]))
    for t0 in range(0,T-1,E_):
        b=t0//KN; h=head(Q[:,t0]); f0=fr if t0 else 0; V=U[:,b:b+k].clone(); j,K,X,e=sim(o1,ar,V,t0); q,v=(Q[:,0].clone(),torch.zeros(m,35,device=D)) if S is None else (S['qp'].clone(),S['qv'].clone())
        for it in range(p):
            Uc=U.clone(); Uc[:,b:b+k]=V; A=rp(ctx(o1,Q,Uc,ar,torch.full_like(ar,t0),q,v)).view(m,8,35,420).clone(); A[:,2+k-1]+=A[:,2+k]; Af=A[:,2+f0:2+k].reshape(m,-1,420); M=Af@Af.transpose(1,2); g=(Af@e[:,:,None])[:,:,0]; x=torch.stack([tr_step(M,g,r,lmin) if lmin else solve(M,g,r) for r in lams],1)*gain # [m,L,free*35]
            x=torch.cat((torch.zeros(m,L,f0,35,device=D),x.view(m,L,k-f0,35)),2); VL=(V[:,None]+rotxy(x,h,True)*SC_).flatten(0,1); jL,KL,XL,eL=sim(oL,aL,VL,t0); a=torch.cat((j[:,None],jL.view(m,L)),1); i=a.argmin(1); acc.append((i>0).float().mean()); w=torch.where(i>0,m+ar*L+i-1,ar)
            V=torch.cat((V,VL))[w]; j=torch.cat((j,jL))[w]; e=torch.cat((e,eL))[w]; X=torch.cat((X,XL))[w]; K=cp(cat(K,KL),w)
        U[:,b:b+k]=V
        if hold: n_=min(E_//KN,G-b-k); U[:,b+k:b+k+n_,:2]=hold*V[:,-1:,:2]; U[:,b+k:b+k+n_,5]=hold*V[:,-1:,5]
        S=K; XX.append(X[:,:E_].clone())
    if out is not None: out['X']=torch.cat(XX,1)
    print('   steps taken: share of windows',round(float(torch.stack(acc).mean()),2),flush=True); return U
