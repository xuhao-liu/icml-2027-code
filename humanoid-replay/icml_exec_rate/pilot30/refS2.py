"""test S again with a forecast whose residual size (one number) and gain per response rank (8 numbers) were calibrated on the design clips (dg/dgh files). after the fact: the measured curves of S are reused, nothing is rolled out except the unedited trajectory.
usage: refS.py first m Tclip T out measured_prefix design_prefix mode(c|cr)"""
P0='/data/private/user8/opensource/icml_exec_rate/'
import glob,sys
MP,DP,MODE=sys.argv[6:9]; sys.argv=sys.argv[:6]
exec(open(P0+'pilot29/specS.py').read().split("\nLAM=3e-4")[0])
LAM=3e-4; TAU=[-1.,-.5,0.,.5,1.]; NM=4096; Ns=[2**j for j in range(13)]; here=cwd+'/'
F=[torch.load(f,weights_only=False) for f in sorted(glob.glob(here+DP+'_[0-9][0-9].pt'))]; qs=list(F[0]['st']); cat=lambda q,n:torch.cat([a['st'][q][n][a['J0']<.1] for a in F]); c_=float(np.exp(np.mean([np.log(float((cat(q,'tot')-cat(q,'lin')).mean()/cat(q,'pres').mean())) for q in qs]))); rk=(cat((8,0.),'dirB')/cat((8,0.),'dirP')).median(0).values.to(D); print('calibration from',len(F),'design clips: residual x',round(c_,3),'gain^2 by rank',rk.cpu().numpy().round(2),flush=True)
noise0=noise
def noise(A,e0,cx,mm): s2,rh,Aq,cn,bet=noise0(A,e0,cx,mm); return s2*c_,rh,Aq,cn,bet
def fc(cx,A,e0,R,gm):
    RC.clear() # the cache is keyed by object id, which is reused once a matrix is freed
    if MODE=='c': return fore2(cx,A,e0,R,gm,.3,0.,Ns,n_=NM)
    # rescale the predicted effect of every proposal direction by its design-clip gain
    k=R.shape[1]; s2,rh,Aq,cn,bet=noise(A,e0,cx,.3); B0=R@Aq; pi=.7*(R.square()@cn[gid])+.3*bet[:,None]*B0.square().sum(2); xe=pi.sum(1).clamp(min=1e-12); Lw=root_(R,cn); s=s2/(1+xe/k_.lk.exp()); r_=1-rh*xe/(35+xe); B=B0*rk[:k].sqrt()[None,:,None]; o=[]
    for _ in range(4):
        mu=e0*r_[:,None]+(torch.randn(W,1,420,device=D,generator=gm)@Lw)[:,0]*(s*PHI*xe).sqrt()[:,None]; z=torch.randn(W,NM,k,device=D,generator=gm); y=(mu[:,None]+z@B+(torch.randn(W,NM,420,device=D,generator=gm)@Lw)*((z.square()@pi[:,:,None])*(s*(1-PHI))[:,None,None]).sqrt()).square().sum(2); o.append(order(y,Ns))
    return torch.stack(o).mean(0)
for ci in range(m):
    torch.manual_seed(ci); Q=Q_[ci:ci+1]; w1=Win(o1,Q,1); U=torch.zeros(1,w1.G,35,device=D); z1=torch.zeros(W,1,w1.k,35,device=D); w1.settle(U,11); S0=w1.S; _,E=runx(w1,U,z1); e0=E[:,0]*WV.sqrt(); J0=e0.square().sum(1); gm=torch.Generator(device=D).manual_seed(900+ci); old=torch.load(here+f'{MP}_{ci:02d}.pt',weights_only=False)
    with torch.no_grad(): cx=context(o1,w1,U,S0); A=net(cx)/30
    l,V=torch.linalg.eigh(A@A.transpose(1,2)); l=l.flip(1); V=V.flip(2); g=(V.transpose(1,2)@(A@e0[:,:,None]))[:,:,0]; RC.clear(); FO={}
    for k in (4,8):
        x=-(V[:,:,:k]@(g[:,:k]/(l[:,:k]+LAM))[:,:,None])[:,:,0]
        for t in TAU: v=(l[:,:k]/l[:,:k].mean(1,keepdim=True))**t; v=(v/v.mean(1,keepdim=True)).sqrt()*(x.norm(dim=1)/k**.5*(1-2**(-16/k))**.5)[:,None]; FO[(k,t)]=fc(cx,A,e0,V[:,:,:k].transpose(1,2)*v[:,:,None],gm).cpu()
    old['fore']=FO; torch.save(old,f'{out}_{ci:02d}.pt'); print(ci,'start cost reproduced',float((J0.cpu()/old['J0']-1).abs().max()),flush=True)
print('JOB_OK')
