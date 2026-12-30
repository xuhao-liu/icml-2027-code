s=open('../pilot26/dimg.py').read(); h=s[s.index('import os,sys'):s.index("CS=float(os.environ['CS'])")]; h=h.replace("K=int(sys.argv[6]); ","").replace("Ns=[2**j for j in range(int(np.log2(K))+1)]; ","")
body='''
"""the best score-only rival we can build: it knows the learned response (directions, curvature, damping) and only lacks the projected residual, which it estimates from score differences C(+r u_i)-C(-r u_i) = 4 r g_i in the k leading directions; n_i pairs per direction. env NOISY=1: every rollout starts from the state of another replay of the motion (start noise 1e-3), as on hardware; else all rollouts share one exact snapshot.
usage: adp.py first m Tclip T out     env K0"""
k=int(os.environ.get('K0','12')); LAM=3e-4; AL=[.03,.1,.3,1.]; PR=[1,2,4,8,16,32]; NOISY=int(os.environ.get('NOISY','0')); SH=[1.,.7,.4]; RS=32
for ci in range(m):
    if os.path.exists(f'{out}_{ci:02d}.pt'): continue
    torch.manual_seed(ci); Q=Q_[ci:ci+1]; w1=Win(o1,Q,1); ar=torch.arange(W,device=D); U=torch.zeros(1,w1.G,35,device=D); z1=torch.zeros(W,1,w1.k,35,device=D); SS=[]; EE=[]
    w1.settle(U,11); base=w1.S; gn=torch.Generator(device=D).manual_seed(77+ci); cp=lambda S:{q:({a:b.clone() for a,b in v.items()} if q=='C' else (v.clone() if torch.is_tensor(v) else v)) for q,v in S.items()}
    for r in range(RS if NOISY else 1):
        w1.S=cp(base)
        if NOISY:
            for _ in range(3): w1.S=cp(w1.S); w1.S['qp'][:,7:]+=1e-3*torch.randn(W,29,device=D,generator=gn); w1.run(U,z1)
        S_=cp(w1.S); _,E=runx(w1,U,z1); SS.append(S_); EE.append(E[:,0]*WV.sqrt())
    EE=torch.stack(EE,1); S0=SS[0]; w1.S=S0; e0=EE[:,0]; J0=EE.square().sum(2).mean(1); g_=torch.Generator(device=D).manual_seed(500+ci)
    with torch.no_grad(): cx=context(o1,w1,U,S0); A=net(cx)/30
    l,V=torch.linalg.eigh(A@A.transpose(1,2)); l=l.flip(1)[:,:k]; V=V.flip(2)[:,:,:k]; w=Win(oN,Q,NB); gv=(V.transpose(1,2)@(A@e0[:,:,None]))[:,:,0]; st=lambda gh:-(V@(gh/(l+LAM))[:,:,None])[:,:,0]; x1=st(gv); R=x1.norm(dim=1)
    SK={}
    if NOISY:
        for q,v in S0.items():
            if q=='C': SK.update({('C',a):torch.stack([x['C'][a] for x in SS]) for a in v})
            else: SK[q]=torch.stack([x[q] for x in SS])
    def pick():
        """start states of NB rollouts per window: one snapshot, or a random replay each"""
        if not NOISY: return sub(S0,ar.repeat_interleave(NB))
        r=torch.randint(RS,(W*NB,),device=D,generator=g_); i=ar.repeat_interleave(NB); return {q:({a:SK['C',a][r,i] for a in v} if q=='C' else SK[q][r,i]) for q,v in S0.items()}
    def simu(x):
        n=x.shape[1]; o=[]
        for c in x.split(NB,1): n_=c.shape[1]; c=torch.cat((c,c[:,:1].expand(-1,NB-n_,-1)),1); z=torch.cat((torch.zeros(W,NB,35,device=D),c),2).view(W,NB,w1.k,35); w.S=pick(); _,E=runx(w,U,rotxy(z,w1.h,True)*SC_); o.append((E*WV.sqrt()).square().sum(2)[:,:n_])
        return torch.cat(o,1)
    M=8 if NOISY else 1; rep=lambda x:simu(x.repeat_interleave(M,1)).view(W,-1,M).mean(2); one=rep(torch.stack([x1*f for f in SH],1)); 
    if NOISY: Xn=torch.stack([st((V.transpose(1,2)@(A@EE[:,r,:,None]))[:,:,0]) for r in range(8)],1); one=torch.stack([simu(Xn*f).mean(1) for f in SH],1)
    res=torch.zeros(W,len(AL),len(PR),len(SH)); dirs=V.transpose(1,2) # [W,k,140]
    for ia,al in enumerate(AL):
        r=al*R; n=PR[-1]; P_=dirs[:,:,None]*r[:,None,None,None]; pl=simu(P_.expand(-1,-1,n,-1).reshape(W,k*n,140)).view(W,k,n); mi=simu(-P_.expand(-1,-1,n,-1).reshape(W,k*n,140)).view(W,k,n); d=(pl-mi)/(4*r[:,None,None])
        gh=torch.stack([st(d[:,:,:p].mean(2)) for p in PR],1); res[:,ia]=torch.stack([rep(gh*f) for f in SH],2).cpu()
        if not NOISY: gh1=st(d[:,:,0]); 
    dv=EE-EE.mean(1,keepdim=True); nz=dv.square().sum((1,2))/max(1,RS-1) if NOISY else torch.zeros(W); B_=V.transpose(1,2)@A; B_=B_/B_.norm(dim=2,keepdim=True); nc=((dv@B_.transpose(1,2)).square().sum((1,2))/max(1,RS-1)) if NOISY else torch.zeros(W); vc=(EE.mean(1)[:,None]*B_).sum(2).square()
    torch.save(dict(one=one.cpu(),res=res,J0=J0.cpu(),AL=AL,PR=PR,SH=SH,k=k,noise=nz.cpu(),noise_ctrl=nc.cpu(),ctrl=vc.cpu(),l=l.cpu(),R=R.cpu(),EE=EE.cpu() if NOISY else None,A=A.cpu() if NOISY else None),f'{out}_{ci:02d}.pt'); ok=J0<.1; f=lambda v:float(v[ok.to(v.device)].mean())*1e4
    print(ci,f'start {f(J0):.1f} noise {f(nz):.2f} of it controllable {f(nc):.2f} | controllable error {f(vc.sum(1)):.1f} | one trajectory {[round(f(one[:,j]),1) for j in range(len(SH))]} | scores: rows probe size, columns pairs per direction',[[round(min(f(res[:,a,p,j]) for j in range(len(SH))),1) for p in range(len(PR))] for a in range(len(AL))],f's {time.time()-t0:.0f}',flush=True)
print('JOB_OK')
'''
open('adp.py','w').write(h+body)
