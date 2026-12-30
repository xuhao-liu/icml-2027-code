"""test S forecast by the formula of theorem 1, windows from the frozen response and residual model. after the fact: the measured curves of S are reused, nothing is rolled out except the unedited trajectory.
usage: refS.py first m Tclip T out measured_prefix design_prefix mode(i|a)"""
P0='/data/private/user8/opensource/icml_exec_rate/'
import glob,sys
MP,DP,MODE=sys.argv[6:9]; sys.argv=sys.argv[:6]
exec(open(P0+'pilot29/specS.py').read().split("\nLAM=3e-4")[0])
F_=[torch.load(f,weights_only=False) for f in sorted(glob.glob(cwd+'/'+DP+'_[0-9][0-9].pt'))]; qs=list(F_[0]['st']); cat_=lambda q,n:torch.cat([a['st'][q][n][a['J0']<.1] for a in F_]); c_=float(np.exp(np.mean([np.log(float((cat_(q,'tot')-cat_(q,'lin')).mean()/cat_(q,'pres').mean())) for q in qs]))); print('calibration from',len(F_),'design clips: residual x',round(c_,3),flush=True)
noise0=noise
def noise(A,e0,cx,mm): s2,rh,Aq,cn,bet=noise0(A,e0,cx,mm); return s2*c_,rh,Aq,cn,bet
LAM=3e-4; TAU=[-1.,-.5,0.,.5,1.]; NM=4096; Ns=[2**j for j in range(13)]; here=cwd+'/'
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
for ci in range(m):
    torch.manual_seed(ci); Q=Q_[ci:ci+1]; w1=Win(o1,Q,1); U=torch.zeros(1,w1.G,35,device=D); z1=torch.zeros(W,1,w1.k,35,device=D); w1.settle(U,11); S0=w1.S; _,E=runx(w1,U,z1); e0=E[:,0]*WV.sqrt(); J0=e0.square().sum(1); gm=torch.Generator(device=D).manual_seed(900+ci); old=torch.load(here+f'{MP}_{ci:02d}.pt',weights_only=False)
    with torch.no_grad(): cx=context(o1,w1,U,S0); A=net(cx)/30
    l,V=torch.linalg.eigh(A@A.transpose(1,2)); l=l.flip(1); V=V.flip(2); g=(V.transpose(1,2)@(A@e0[:,:,None]))[:,:,0]; RC.clear(); FO={}
    for k in (4,8):
        x=-(V[:,:,:k]@(g[:,:k]/(l[:,:k]+LAM))[:,:,None])[:,:,0]
        for t in TAU: v=(l[:,:k]/l[:,:k].mean(1,keepdim=True))**t; v=(v/v.mean(1,keepdim=True)).sqrt()*(x.norm(dim=1)/k**.5*(1-2**(-16/k))**.5)[:,None]; FO[(k,t)]=fc(cx,A,e0,V[:,:,:k].transpose(1,2)*v[:,:,None],gm).cpu()
    old['fore']=FO; torch.save(old,f'{out}_{ci:02d}.pt'); print(ci,'start cost reproduced',float((J0.cpu()/old['J0']-1).abs().max()),flush=True)
print('JOB_OK')
