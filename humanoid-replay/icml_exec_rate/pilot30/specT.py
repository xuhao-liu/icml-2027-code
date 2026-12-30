"""test T, alignment of the proposal with the target. k=8 leading response directions, coordinates x_i. every arm has the same variance in every direction (the split lambda^T0 of test S); the coordinates are correlated with coefficient rho, corr(x_i,x_j)=rho s_i s_j. arm 'with': s_i = signs of the damped step. arm 'against': the same with the signs of a subset flipped, chosen before any edited rollout so that the common factor has the smallest overlap with the step in the response metric. arm 'none': rho=0.
the two correlated arms have the same dimension, the same proposal power, the same variance in every direction, the same eigenvalues of Sigma and of H0^(1/2) Sigma H0^(1/2) (H0 = squared response, diagonal here), the same target and start. forecasts are written to disk before any edited rollout: Monte Carlo of the frozen models and the closed form of theorem 1.
usage: specT.py first m Tclip T out      env as specS.py, RHO, T0"""
import itertools; P0='/data/private/user8/opensource/icml_exec_rate/'
exec(open(P0+'pilot29/specS.py').read().split("\nLAM=3e-4")[0])
LAM=3e-4; k=8; NM=4096; Ns=[2**j for j in range(13)]; RHO=float(os.environ.get('RHO','.8')); T0=float(os.environ.get('T0','0')); FL=torch.tensor([(1,)+f for f in itertools.product((1,-1),repeat=k-1)],device=D).float()
exec('@torch.no_grad()\n'+open(P0+'pilot30/refL.py').read().split('def fc(')[1].join(['def closed1(','']).split('\nfor ci in range(m):')[0].replace('cx,A,e0,R,gm','cx,A,e0,R,MODE'))
for ci in range(m):
    if os.path.exists(f'{out}_{ci:02d}.pt'): continue
    torch.manual_seed(ci); Q=Q_[ci:ci+1]; w1=Win(o1,Q,1); ar=torch.arange(W,device=D); U=torch.zeros(1,w1.G,35,device=D); z1=torch.zeros(W,1,w1.k,35,device=D); w1.settle(U,11); S0=w1.S; _,E=runx(w1,U,z1); e0=E[:,0]*WV.sqrt(); J0=e0.square().sum(1); g_=torch.Generator(device=D).manual_seed(500+ci); gm=torch.Generator(device=D).manual_seed(900+ci)
    with torch.no_grad(): cx=context(o1,w1,U,S0); A=net(cx)/30
    l,V=torch.linalg.eigh(A@A.transpose(1,2)); l=l.flip(1); V=V.flip(2); g=(V.transpose(1,2)@(A@e0[:,:,None]))[:,:,0]; w=Win(oN,Q,NB); RC.clear()
    a=-g[:,:k]/(l[:,:k]+LAM); x=(V[:,:,:k]@a[:,:,None])[:,:,0]; d=(l[:,:k]/l[:,:k].mean(1,keepdim=True))**T0; d=(d/d.mean(1,keepdim=True)).sqrt()*(x.norm(dim=1)/k**.5*(1-2**(-16/k))**.5)[:,None]; sg=torch.where(a>=0,1.,-1.); ov=(FL[None]*(l[:,:k]*d*a.abs())[:,None]).sum(2).abs(); fl=FL[ov.argmin(1)]; Id=torch.eye(k,device=D)
    def Rr(s,rho): C=(1-rho)*Id+rho*s[:,:,None]*s[:,None,:]; L_=torch.linalg.cholesky(C); return L_.transpose(1,2)@(d[:,:,None]*V[:,:,:k].transpose(1,2)) # x = z @ R, z iid
    RR=dict(none=Rr(sg,0.),against=Rr(sg*fl,RHO)); RR['with']=Rr(sg,RHO); FO={};CL={}
    for q,R in RR.items(): FO[q]=fore2(cx,A,e0,R,gm,.3,0.,Ns,n_=NM).cpu(); CL[q]=closed1(cx,A,e0,R,'a').cpu(); RC.clear()
    G=lambda R:torch.linalg.eigvalsh((R@A)@(R@A).transpose(1,2)); same=float((G(RR['with'])/G(RR['against'])-1).abs().max())
    rec=dict(arms=list(RR),fore=FO,closed=CL,fstep=step2(cx,A,e0,x[:,None],.3)[:,0].cpu(),J0=J0.cpu(),l=l[:,:16].cpu(),ov=(ov.min(1).values/(l[:,:k]*d*a.abs()).sum(1)).cpu(),flips=fl.cpu(),same=same,time=time.time()); torch.save(rec,f'{out}_{ci:02d}_forecast.pt')
    if os.environ.get('FC'): continue
    def simu(x):
        n=x.shape[1]; x=torch.cat((x,x[:,:1].expand(-1,NB-n,-1)),1); z=torch.cat((torch.zeros(W,NB,35,device=D),x),2).view(W,NB,w1.k,35); w.S=sub(S0,ar.repeat_interleave(NB)); _,E=runx(w,U,rotxy(z,w1.h,True)*SC_); return (E*WV.sqrt()).square().sum(2)[:,:n]
    mst=simu(x[:,None])[:,0]; ms={q:order(torch.cat([simu(torch.randn(W,NB,k,device=D,generator=g_)@r) for _ in range(NM//NB)],1)[:,:NM],Ns).cpu() for q,r in RR.items()}
    rec.update(step=mst.cpu(),meas=ms); torch.save(rec,f'{out}_{ci:02d}.pt'); print(ci,f's {time.time()-t0:.0f} spectra differ by at most {same:.1e}, overlap left in the flipped arm {float(rec["ov"].mean()):.3f}',flush=True)
print('JOB_OK')
