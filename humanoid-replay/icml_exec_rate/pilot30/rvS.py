"""the score-only rival that knows the response, probe size and number of directions tuned on the design clips (dg/dgh), measured on the clips of test S. usage: rvS.py first m Tclip T out"""
P0='/data/private/user8/opensource/icml_exec_rate/'
exec(open(P0+'pilot29/specS.py').read().split("\nLAM=3e-4")[0])
LAM=3e-4; O=[]
for ci in range(m):
    torch.manual_seed(ci); Q=Q_[ci:ci+1]; w1=Win(o1,Q,1); ar=torch.arange(W,device=D); U=torch.zeros(1,w1.G,35,device=D); z1=torch.zeros(W,1,w1.k,35,device=D); w1.settle(U,11); S0=w1.S; _,E=runx(w1,U,z1); e0=E[:,0]*WV.sqrt(); J0=e0.square().sum(1)
    with torch.no_grad(): cx=context(o1,w1,U,S0); A=net(cx)/30
    l,V=torch.linalg.eigh(A@A.transpose(1,2)); l=l.flip(1); V=V.flip(2); g=(V.transpose(1,2)@(A@e0[:,:,None]))[:,:,0]; w=Win(oN,Q,NB)
    def simu(x):
        n=x.shape[1]; x=torch.cat((x,x[:,:1].expand(-1,NB-n,-1)),1); z=torch.cat((torch.zeros(W,NB,35,device=D),x),2).view(W,NB,w1.k,35); w.S=sub(S0,ar.repeat_interleave(NB)); _,E=runx(w,U,rotxy(z,w1.h,True)*SC_); return (E*WV.sqrt()).square().sum(2)[:,:n]
    X=[-(V[:,:,:k]@(g[:,:k]/(l[:,:k]+LAM))[:,:,None])[:,:,0] for k in (4,8)]; st=simu(torch.stack(X,1)); r_=dict(J0=J0.cpu(),step=st.cpu())
    for nd,r in ((4,1.),(4,2.),(8,2.),(12,2.)):
        rr=r*X[1].norm(dim=1)[:,None]; pr=torch.cat((V[:,:,:nd].transpose(1,2),-V[:,:,:nd].transpose(1,2)),1)*rr[:,None]; sc=simu(pr); gh=(sc[:,:nd]-sc[:,nd:])/(4*rr); r_[(nd,r)]=simu(-(V[:,:,:nd]@(gh/(l[:,:nd]+LAM))[:,:,None]).transpose(1,2))[:,0].cpu(); r_[('best',nd,r)]=torch.minimum(sc.min(1).values.cpu(),r_[(nd,r)])
    O.append(r_); print(ci,flush=True)
torch.save(O,out+'.pt'); ok=[a['J0']<.1 for a in O]; c=lambda f:np.concatenate([(f(a)/a['J0'])[o].numpy() for a,o in zip(O,ok)]); wh=np.concatenate([[i]*int(o.sum()) for i,o in enumerate(ok)]); base=c(lambda a:a['step'][:,0]); rn=np.random.default_rng(0); print('windows',len(base),'one trajectory k=4,8:',base.mean().round(3),c(lambda a:a['step'][:,1]).mean().round(3))
b8=c(lambda a:a['step'][:,1])
for k in O[0]:
    if isinstance(k,tuple):
        v=c(lambda a:a[k]); d=np.array([(v-b8)[np.concatenate([np.flatnonzero(wh==i) for i in rn.integers(0,m,m)])].mean() for _ in range(2000)]); print(k,'cost left',v.mean().round(3),'minus one trajectory (k=8)',(v-b8).mean().round(3),np.quantile(d,[.05,.95]).round(3))
print('JOB_OK')
