"""why the forecast of the search bits runs low: in every window the true linear map, mean and residual of the error under the proposal are measured and put into the forecast one after the other.
also: the 24-score rival with several probe sizes. design clips only. usage: diag.py first m Tclip T out   (env as specS.py)"""
P0='/data/private/user8/opensource/icml_exec_rate/'
exec(open(P0+'pilot29/specS.py').read().split("\nLAM=3e-4")[0])
LAM=3e-4; TAUD=[-1.,0.,1.]; NM=1024; Nd=[2**j for j in range(11)]; MMx,PSx=.3,0.; RAD=[.05,.1,.25,.5,1.,2.]
for ci in range(m):
    if os.path.exists(f'{out}_{ci:02d}.pt'): continue
    torch.manual_seed(ci); Q=Q_[ci:ci+1]; w1=Win(o1,Q,1); ar=torch.arange(W,device=D); U=torch.zeros(1,w1.G,35,device=D); z1=torch.zeros(W,1,w1.k,35,device=D); w1.settle(U,11); S0=w1.S; _,E=runx(w1,U,z1); e0=E[:,0]*WV.sqrt(); J0=e0.square().sum(1); g_=torch.Generator(device=D).manual_seed(700+ci); gm=torch.Generator(device=D).manual_seed(1100+ci)
    with torch.no_grad(): cx=context(o1,w1,U,S0); A=net(cx)/30
    l,V=torch.linalg.eigh(A@A.transpose(1,2)); l=l.flip(1); V=V.flip(2); g=(V.transpose(1,2)@(A@e0[:,:,None]))[:,:,0]; w=Win(oN,Q,NB); RC.clear()
    def simuE(x):
        n=x.shape[1]; x=torch.cat((x,x[:,:1].expand(-1,NB-n,-1)),1); z=torch.cat((torch.zeros(W,NB,35,device=D),x),2).view(W,NB,w1.k,35); w.S=sub(S0,ar.repeat_interleave(NB)); _,E=runx(w,U,rotxy(z,w1.h,True)*SC_); return (E*WV.sqrt())[:,:n]
    X=[-(V[:,:,:k]@(g[:,:k]/(l[:,:k]+LAM))[:,:,None])[:,:,0] for k in (4,8)]; Es=simuE(torch.stack(X,1)); step=Es.square().sum(2)
    rec=dict(J0=J0.cpu(),step=step.cpu(),cur={},st={})
    p_=torch.stack([(x[:,None]@A)[:,0] for x in X],1); d_=Es-e0[:,None]; rec['stepgain']=((d_*p_).sum(2)/p_.square().sum(2)).cpu(); rec['stepcos']=((d_*p_).sum(2)/(p_.norm(dim=2)*d_.norm(dim=2))).cpu()
    with torch.no_grad():
      s2,rh,Aq,cn,bet=noise(A,e0,cx,MMx)
      for i,k in enumerate((4,8)):
        x=X[i]
        for t in TAUD:
            v=(l[:,:k]/l[:,:k].mean(1,keepdim=True))**t; v=(v/v.mean(1,keepdim=True)).sqrt()*(x.norm(dim=1)/k**.5*(1-2**(-16/k))**.5)[:,None]; R=V[:,:,:k].transpose(1,2)*v[:,:,None]; RC.clear(); Bp=R@Aq; Bn=R@A
            Z=[];Y=[]
            for _ in range(NM//NB): z=torch.randn(W,NB,k,device=D,generator=g_); Z.append(z); Y.append(simuE(z@R))
            Z=torch.cat(Z,1); Y=torch.cat(Y,1); Z1=torch.cat((torch.ones(W,NM,1,device=D),Z),2); H=torch.linalg.solve(Z1.transpose(1,2)@Z1,Z1.transpose(1,2)@Y); mu,B=H[:,0],H[:,1:]; Rs=Y-Z1@H
            iu=torch.triu_indices(k,k,device=D); Zq=Z[:,:,iu[0]]*Z[:,:,iu[1]]; Z2=torch.cat((Z1,Zq),2); H2=torch.linalg.solve(Z2.transpose(1,2)@Z2+1e-3*torch.eye(Z2.shape[2],device=D),Z2.transpose(1,2)@Y); Rq=Y-Z2@H2
            tot=(Y-Y.mean(1,keepdim=True)).square().sum(2).mean(1); lin=B.square().sum((1,2)); rq=Rq.square().sum(2).mean(1)
            pi=(1-MMx)*(R.square()@cn[gid])+MMx*bet[:,None]*Bp.square().sum(2); xe=pi.sum(1).clamp(min=1e-12); s=s2/(1+xe/k_.lk.exp()); r_=1-rh*xe/(35+xe)
            Y2=simuE(Z[:,:NB]@R); rep=(Y2-Y[:,:NB]).square().sum(2).mean(1)/2
            f0=fore2(cx,A,e0,R,gm,MMx,PSx,Nd,n_=2048); me=order(Y.square().sum(2),Nd)
            def mc(mu_,B_,res):
                o=[]
                for _ in range(4):
                    z=torch.randn(W,NM,k,device=D,generator=gm); y=mu_[:,None]+z@B_
                    if res=='pred': Lw=root_(R,cn); y=y+(torch.randn(W,1,420,device=D,generator=gm)@Lw)*(s*PHI*xe).sqrt()[:,None,None]+(torch.randn(W,NM,420,device=D,generator=gm)@Lw)*(((z*z)@pi[:,:,None]).sqrt()*(s*(1-PHI)).sqrt()[:,None,None])
                    elif res=='emp': y=y+Rs[:,torch.randperm(NM,device=D)]
                    o.append(order(y.square().sum(2),Nd))
                return torch.stack(o).mean(0)
            gn_=((B*Bp).sum((1,2))/Bp.square().sum((1,2)))
            C=dict(meas=me,fore=f0,pred=mc(e0*r_[:,None],Bp,'pred'),gain=mc(e0*r_[:,None],Bp*gn_[:,None,None],'pred'),B=mc(e0*r_[:,None],B,'pred'),Bmu=mc(mu,B,'pred'),Bmures=mc(mu,B,'emp'),nores=mc(mu,B,None))
            rec['cur'][(k,t)]={a:b.cpu() for a,b in C.items()}
            rec['st'][(k,t)]=dict(tot=tot.cpu(),lin=lin.cpu(),quad=(tot-lin-rq).cpu(),rep=rep.cpu(),plin=Bp.square().sum((1,2)).cpu(),nlin=Bn.square().sum((1,2)).cpu(),pres=(s*xe).cpu(),gain=gn_.cpu(),cos=((B*Bp).sum((1,2))/(B.norm(dim=(1,2))*Bp.norm(dim=(1,2)))).cpu(),shift=((mu-e0)*e0).sum(1).cpu()/J0.cpu(),shift2=(mu-e0).square().sum(1).cpu(),dirB=B.square().sum(2).cpu(),dirP=Bp.square().sum(2).cpu())
      rec['rival']={}
      for nd in (4,8,12):
        for r in RAD:
            rr=r*X[1].norm(dim=1)[:,None]; pr=torch.cat((V[:,:,:nd].transpose(1,2),-V[:,:,:nd].transpose(1,2)),1)*rr[:,None]; sc=simuE(pr).square().sum(2); gh=(sc[:,:nd]-sc[:,nd:])/(4*rr); rec['rival'][(nd,r)]=simuE(-(V[:,:,:nd]@(gh/(l[:,:nd]+LAM))[:,:,None]).transpose(1,2)).square().sum(2)[:,0].cpu()
    torch.save(rec,f'{out}_{ci:02d}.pt'); print(ci,f's {time.time()-t0:.0f}',flush=True)
print('JOB_OK')
