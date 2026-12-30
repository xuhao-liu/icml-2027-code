def fc(cx,A,e0,R,gm):
    """theorem 1(a) at the scale of the proposal, no sampling: the smallest mean cost of a law within relative entropy ln N - 1 + 1/N of the proposal (exponential tilt by beta)"""
    RC.clear()
    s2,rh,Aq,cn,bet=noise(A,e0,cx,.3); B=(R@Aq).double(); pi=.7*(R.square()@cn[gid])+.3*bet[:,None]*(R@Aq).square().sum(2); xe=pi.sum(1).clamp(min=1e-12); trK=root_(R,cn).square().sum((1,2)); s=s2/(1+xe/k_.lk.exp()); b_=(e0*(1-rh*xe/(35+xe))[:,None]).double(); M_=.7*((R*cn[gid])@R.transpose(1,2)).double()+.3*bet[:,None,None].double()*(B@B.transpose(1,2)); H=B@B.transpose(1,2)+(s*(1-PHI)*trK)[:,None,None].double()*M_; Bb=(B@b_[:,:,None])[:,:,0]; p,V=torch.linalg.eigh(H); p=p.clamp(min=1e-18); u2=(V.transpose(1,2)@Bb[:,:,None])[:,:,0].square()/p; D0=u2.sum(1); f0=b_.square().sum(1)-D0+(s*PHI*xe*trK).double(); o=[]
    for N in Ns: o.append(f0+tilt(u2,p,float(np.log(N)-1+1/N)))
    return torch.stack(o,1).float()
def tilt(u2,p,kap):
    if kap<=0: return u2.sum(1)+p.sum(1)
    lo=torch.full((len(p),1),-60.,device=p.device,dtype=torch.double); hi=torch.full_like(lo,80.)
    def f(l): b=l.exp(); q=1+2*b*p; mu=(u2/q**2+p/q).sum(1,keepdim=True); return .5*torch.log(q).sum(1,keepdim=True)+b*((u2/q).sum(1,keepdim=True)-mu),mu
    for _ in range(90): md=(lo+hi)/2; big=f(md)[0]>kap; lo,hi=torch.where(big,lo,md),torch.where(big,md,hi)
    return f((lo+hi)/2)[1][:,0]
