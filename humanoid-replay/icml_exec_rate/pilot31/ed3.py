"""editors on whole replays, several settings side by side in one simulator batch. usage: ed2.py first m T out resp "iters L M" setting ...     (all settings share iterations, number of candidates L and replays M)
setting: comma list key=value.  lam: dampings a/b/c (L of them); wg weight of the global error; wl of the start-reset error; r clip of the step (rms units per knot); mult: damping factor after a rejected iteration, dec after an accepted one
al: weight of the new measurement in the running estimate of the error (1 = only the last replays); upd: >0 Bayes update of the response with all replays of the clip, value = noise-to-prior ratio; sp: dither of the replays (units); rej=0: always move to the best candidate; seg: 1 = choose the candidate per segment"""
from wr import *
from dim_src import other
first,m,T=map(int,sys.argv[1:4]); out=sys.argv[4]; resp=sys.argv[5]; HG=os.environ.get('TRK')=='h'
if HG:
    from hg import HTTC,ema
    TTC=HTTC
CNT=[0]; base_=TTC.run
def run_(s,cmd,ref,H,*a,**k): CNT[0]+=H*s.n; return base_(s,cmd,ref,H,*a,**k)
TTC.run=run_
Q=other(os.environ['SRC'],first,m,T); Q=ema(Q) if HG else Q; m=len(Q); g,gy=(.25,0.) if HG else (.8,.3); G=T//KN+6; W=len(range(0,T-1,20)); RP=int(os.environ.get('RP','16')); rp=JR(resp); kw=2*torch.arange(W,device=D); h=head(Q[:,20*torch.arange(W,device=D)]); R_={}; f_=out+'.json'; I2=torch.eye(2,device=D)
if os.path.exists(f_): R_=json.load(open(f_))
def sync(): torch.cuda.synchronize(); return time.time()
OO={}
def sims(mid,U,seed):
    n=len(mid)
    if n not in OO: OO.clear(); torch.cuda.empty_cache(); OO[n]=TTC(n)
    return sim(OO[n],Q,mid,U,g,gy,seed)
def judge(nms,U,t,st):
    """U [a,m,G,35]"""
    a=len(U); o8=TTC(a*m*RP); QQ=Q.repeat(a,1,1); v=replay(o8,QQ,U.flatten(0,1),g,R=RP,gy=gy,parts=True); v=[x.reshape(a,m) for x in v]
    for i,nm in enumerate(nms):
        w=[x[i] for x in v]; R_[nm]=dict(glob=w[0].tolist(),loc=w[1].tolist(),fall=w[2].tolist(),bias=w[3].tolist(),var=w[4].tolist(),t=t/a,steps=st/a); x=np.log(w[0]); print(f'{nm:60s} | geo {np.exp(x.mean()):6.2f} mean {w[0].mean():6.2f} | local {np.exp(np.log(w[1]).mean()):5.2f} | falls {100*w[2].mean():4.1f}% | offset cm repeatable {max(w[3].mean(),0)**.5:5.1f} replay {w[4].mean()**.5:5.1f} | steps {st/a/(m*W):6.0f} | s/clip {t/m/a:.1f}',flush=True)
        if os.environ.get('SAVE'): torch.save(dict(U=U[i].half().cpu()),f'{out}_{nm.replace("/","_").replace(":","-").replace(" ","_")}.pt')
    json.dump(R_,open(f_,'w')); del o8; torch.cuda.empty_cache()
def bjac(A,h,sat,g):
    """as wr.jac for a batch of motions: A [c,W,280,420], h [c,W,2], sat [c,K,2] -> J [c,W,420,n], O [c,W,2,n]"""
    c=len(A); n=G*35; Rh=torch.stack((torch.stack((h[...,0],h[...,1]),-1),torch.stack((-h[...,1],h[...,0]),-1)),2); At=A.transpose(2,3).reshape(c,W,10,14,3,8,35); pel=(At[:,:,:,:,:2]/SQ[None,None,:,:,:2,None,None]).mean(3); pel=torch.einsum('cwba,cwsbkd->cwsakd',Rh,pel); inw=lambda M:torch.cat((torch.einsum('cw...i,cwij->cw...j',M[...,:2],Rh),M[...,2:]),-1); pel=inw(pel); Aw=inw(At.flatten(2,4)); del At
    Ro=torch.zeros(c,2*W+3,2,n,device=D); Rf=torch.zeros(c,G+12,2,n,device=D); rs=torch.zeros(c,2,n,device=D)
    def ux(q): r=Rf[:,min(q,G+11)].clone(); \
        (q<G) and (r[:,0,q*35].add_(sc),r[:,1,q*35+1].add_(sc)); return r
    def act(P,b,last):
        r=torch.zeros(c,P.shape[1],n,device=D); u0=ux(b)
        for i in range(last+1):
            q=b-2+i
            if 0<=q<G: r[:,:,q*35+2:q*35+35]+=P[:,:,i,2:]
            if q>=0: r+=P[:,:,i,:2]@(ux(q)-u0)/sc
        return r
    for j in range(W):
        b=2*j
        for k,P,last in ((b+1,(pel[:,j,1]+pel[:,j,2])/2,4),(b+2,pel[:,j,4],5)):
            Ro[:,k]=Ro[:,b]+act(P,b,last); sk=-g*(Ro[:,k]+rs)
            if k-1<sat.shape[1]: sk=sk*sat[:,k-1,:,None]
            Rf[:,k+2:]+=sk[:,None]; rs=sk
    return torch.stack([act(Aw[:,j],2*j,7) for j in range(W)],1),Ro[:,kw]
PW=torch.zeros(10,14,3,2,device=D); PW[:,:,0,0]=SQ[...,0]; PW[:,:,1,1]=SQ[...,1]; PW=PW.view(420,2)
def step(A,h,sat,e,o,ok,wg,wl,lams,fbg):
    """joint damped steps of a batch of motions. returns x [c,L,G,35], predicted change operators are not kept"""
    c=len(A); n=G*35; J,O=bjac(A,h,sat,fbg); Rh=torch.stack((torch.stack((h[...,0],h[...,1]),-1),torch.stack((-h[...,1],h[...,0]),-1)),2); w=ok[:,:,None].expand(-1,-1,42).reshape(1,W,420); PO=torch.einsum('ia,cwab->cwib',PW,Rh); X=[]
    for i in range(c):
        H=0.; gg=0.
        for q,Jc,rc in ((wl[i],J[i],e[i]),(wg[i],None,e[i]+(PO[i]@o[i][:,:,None])[:,:,0])):
            if q:
                if Jc is None: Jc=J[i]+PO[i]@O[i]
                Jw=(Jc*w[0,:,:,None]).flatten(0,1); H=H+q*(Jw.T@Jw); gg=gg+q*(Jw.T@(rc*w[0]).flatten())
        xs=[]
        wk=(torch.arange(G,device=D)//2).clamp(max=W-1)
        for l in lams[0][i]:
            l=(l*lams[1][i][wk]).repeat_interleave(35); B=H.clone(); B.diagonal().add_(l); C,bad=torch.linalg.cholesky_ex(B)
            if int(bad): B=H.double(); B.diagonal().add_(l+1e-6*float(H.diagonal().max())); C=torch.linalg.cholesky(B); x=-torch.cholesky_solve(gg.double()[:,None],C)[:,0].float()
            else:
                x=-torch.cholesky_solve(gg[:,None],C)[:,0]
                for _ in range(2): r=gg+H@x+l*x; x=x-torch.cholesky_solve(r[:,None],C)[:,0]
            xs.append(x)
        X.append(torch.stack(xs))
    X=torch.stack(X); dE=torch.einsum('cwin,cln->clwi',J,X); dO=torch.einsum('cwin,cln->clwi',O,X); return X.view(c,-1,G,35),dE,dO
def feats(dU,hh):
    """executed edits [n,G,35] in units -> what the windows see [n,W,280]: heading axes, horizontal part relative to the knot at the window start. hh [n,W,2]"""
    f=torch.stack([feat8(dU,2*j) for j in range(W)],1); r0=f[:,:,2:3,:2].clone(); v=torch.ones(8,device=D); f=f.clone(); f[...,:2]=f[...,:2]-r0; f[:,0,:2,:2]=0.; s=f.shape; return rotxy(f.flatten(0,1),hh.flatten(0,1)).view(*s).flatten(2)
def gn(it,L,M,P):
    a=len(P); am=a*m; col=lambda k,d:torch.tensor([float(p.get(k,d)) for p in P],device=D).repeat_interleave(m); lams=torch.tensor([[float(v) for v in p['lam'].split('/')] for p in P],device=D).repeat_interleave(m,0); assert lams.shape[1]==L
    wg,wl,r,mult,dec,al,upd,sp,rej,fb=[col(k,d) for k,d in (('wg',1),('wl',1),('r',0),('mult',4),('dec',1),('al',1),('upd',0),('sp',0),('rej',1),('fb',1))]; clip=torch.arange(m,device=D).repeat(a); hh=h[clip]; ar=torch.arange(am,device=D); o1=TTC(m*W); U=torch.zeros(am,G,35,device=D); gen=torch.Generator(device=D).manual_seed(7)
    wsc=lambda R:R['glob']+3*R['loc']+500*R['bad']
    def wsw(R,L_,M_):
        """score of every window [am,L_,W], mean over replays: global + 3 local error in cm of its 20 frames, 500 after a fall"""
        E=R['E'][:,1:]; n_=len(E); lo=E.clone(); lo[...,:2]-=E[...,:2].mean(2,keepdim=True); y=100*(E.norm(dim=-1).mean(2)+3*lo.norm(dim=-1).mean(2)); F=y.shape[1]; w_=(torch.arange(F,device=D)//5).clamp(max=W-1); z=torch.zeros(n_,W,device=D).index_add_(1,w_,y)/torch.bincount(w_,minlength=W); return (z+500*R['badw']).view(am,L_,M_,W).mean(2)
    bk=int(P[0].get('bk',0)); wb=(torch.arange(W,device=D)//bk).clamp(max=W//bk-1) if bk else None
    def lin(R,sel,M_):
        """sel [am,W]: robot (first of M_ replays) that supplies every window"""
        if sel.dim()==1: sel=sel[:,None].expand(-1,W)
        wi=torch.arange(W,device=D)[None,None]; ix=(sel[:,None]+torch.arange(M_,device=D)[None,:,None]) # am,M_,W
        n_=len(R['E']); F=R['E'].shape[1]; fr=5*torch.arange(W,device=D)[:,None]+torch.arange(1,11,device=D); ok=(fr<F).float(); fr=fr.clamp(max=F-1); e=R['E'][ix[...,None],fr[None,None]].clone(); o=R['off'][ix,kw[None,None]]; e[...,:2]-=o[:,:,:,None,None]; hx,hy=hh[:,None,:,0,None,None],hh[:,None,:,1,None,None]; e=torch.stack((hx*e[...,0]+hy*e[...,1],-hy*e[...,0]+hx*e[...,1],e[...,2]),-1); e=(e*SQ).view(am,M_,W,420)
        s1=sel; q_,v_=torch.zeros(am,2*W,36,device=D),torch.zeros(am,2*W,35,device=D); q_[:,kw]=R['q'][s1,kw[None]]; v_[:,kw]=R['v'][s1,kw[None]]; kn=torch.arange(G,device=D); wk=(kn//2).clamp(max=W-1); Ue=R['U'][s1[:,wk],kn[None]]; ks=torch.arange(R['sat'].shape[1],device=D); sat=R['sat'][ix[:,:,(ks//2).clamp(max=W-1)],ks[None,None]].mean(1).round()
        return e,o,ok,dict(q=q_,v=v_,U=Ue,sat=sat)
    def lin_old(R,sel,M_):
        ix=(sel[:,None]+torch.arange(M_,device=D)).flatten(); e,ok=winerr(R['E'][ix],R['off'][ix],hh.repeat_interleave(M_,0)); e=(e*SQ).view(am,M_,W,420); o=R['off'][ix].view(am,M_,-1,2)[:,:,kw]; c=pick(R,sel); c={k:c[k] for k in ('q','v','U')}; c['sat']=R['sat'][ix].view(am,M_,-1,2).mean(1).round(); return e,o,ok,c
    M0=max(2,M); R=sims(clip.repeat_interleave(M0),U.repeat_interleave(M0,0),100); s0=wsc(R).view(am,M0).mean(1); e,o,ok,c=lin(R,ar*M0,M0); BX=BE=None; Uexe=R['U'].view(am,M0,G,35); hist=[(Uexe,e)] if float(upd.max()) else None; e,o=e.mean(1),o.mean(1); mu=torch.ones(am,W,device=D); SB=s0.clone(); UB=U.clone(); S0b=(torch.zeros(am,int(wb.max())+1,device=D).index_add_(1,wb,wsw(R,1,M0)[:,0])/torch.bincount(wb)) if bk else None; tr=[[] for _ in P]; [tr[i].append(round(float(R['glob'].view(a,m,M0).mean(2)[i].log().mean().exp()),1)) for i in range(a)]
    for i in range(it):
        X=[];DE=[];DO=[]
        for s in range(0,am,8):
            ix=ar[s:s+8]; k=len(ix); cc={q:v[ix] for q,v in c.items()}; o1n=OO1(k); A=rp(ctx(o1n,Q[clip[ix]],cc['U'],torch.arange(k,device=D).repeat_interleave(W),(torch.arange(W,device=D)*20).repeat(k),cc['q'][:,kw].flatten(0,1),cc['v'][:,kw].flatten(0,1))).view(k,W,280,420).clone()
            if hist is not None:
                xh=torch.cat([u[ix] for u,_ in hist],1); eh=torch.cat([v[ix] for _,v in hist],1); N=xh.shape[1]; f=feats(((xh-cc['U'][:,None])/SC_).flatten(0,1),hh[ix].repeat_interleave(N,0)).view(k,N,W,280).transpose(1,2); de=(eh-e[ix][:,None]).transpose(1,2); res=de-f@A; K=f@f.transpose(2,3); K=K+torch.where(upd[ix]>0,upd[ix],torch.ones_like(upd[ix]))[:,None,None,None]*torch.eye(N,device=D); u_=(upd[ix]>0).float()[:,None,None,None]; A=A+u_*(f.transpose(2,3)@torch.linalg.solve(K,res))
            x,dE,dO=step(A,hh[ix],cc['sat'],e[ix],o[ix],ok,wg[ix].tolist(),wl[ix].tolist(),(lams[ix][:,:,None],mu[ix]),g if float(fb.min())==1 else 0.); X.append(x); DE.append(dE); DO.append(dO)
        X,DE,DO=torch.cat(X),torch.cat(DE),torch.cat(DO); sh=X.square().mean(3,keepdim=True).sqrt(); f=torch.where(r[:,None,None,None]>0,r[:,None,None,None]/sh.clamp(min=r[:,None,None,None].clamp(min=1e-9)),torch.ones_like(sh)).clamp(max=1.); X=X*f
        V=(U[:,None]+X*SC_)[:,:,None].expand(-1,-1,M,-1,-1); V=V+sp[:,None,None,None,None]*torch.randn(am,L,M,G,35,device=D,generator=gen)*SC_ if float(sp.max()) else V
        R=sims(clip.repeat_interleave(L*M),V.flatten(0,2),101+i); sc_=wsc(R).view(am,L,M).mean(2)
        for l in range(L): bt=sc_[:,l]<SB; SB=torch.where(bt,sc_[:,l],SB); UB=torch.where(bt[:,None,None],U+X[:,l]*SC_,UB)
        if bk: # every block of windows takes its own candidate
            nb=int(wb.max())+1; sw=wsw(R,L,M); sb=torch.zeros(am,L,nb,device=D).index_add_(2,wb,sw)/torch.bincount(wb); vb,jb=sb.min(1); kb=(vb<S0b)|(rej[:,None]==0); S0b=torch.where(kb,vb,S0b); j=jb[:,wb]; keep=kb[:,wb]
        else: v,j=sc_.min(1); keep=(v<s0)|(rej==0); s0=torch.where(keep,v,s0); j=j[:,None].expand(-1,W); keep=keep[:,None].expand(-1,W)
        en,on,_,cn=lin(R,ar[:,None]*L*M+j*M,M)
        if hist is not None: ea,_=winerr(R['E'],R['off'],hh.repeat_interleave(L*M,0)); hist.append((R['U'].view(am,L*M,G,35),(ea*SQ).view(am,L*M,W,420)))
        wi=torch.arange(W,device=D)[None]; pe,po=e+DE[ar[:,None],j,wi],o+DO[ar[:,None],j,wi]; b_=al[:,None,None]; en_=b_*en.mean(1)+(1-b_)*pe; on_=b_*on.mean(1)+(1-b_)*po; w=lambda x,y,k_:torch.where(k_.view(*k_.shape,*[1]*(x.dim()-2)),x,y); kn=torch.arange(G,device=D); wk=(kn//2).clamp(max=W-1); jk,kk=j[:,wk],keep[:,wk]; U=w(U+X[ar[:,None],jk,kn[None]]*SC_,U,kk); e=w(en_,e,keep); o=w(on_,o,keep); k2=keep.repeat_interleave(2,1); ks=(torch.arange(c['sat'].shape[1],device=D)//2).clamp(max=W-1); c=dict(q=w(cn['q'],c['q'],k2),v=w(cn['v'],c['v'],k2),U=w(cn['U'],c['U'],kk),sat=w(cn['sat'],c['sat'],keep[:,ks])); mu=torch.where(keep,mu*dec[:,None],mu*mult[:,None]).clamp(max=1e3)
        j=j[:,0]; keep=keep.float().mean(1)>.5
        for q in range(a): gb=R['glob'].view(a,m,L,M).mean(3)[q].log().mean(0).exp(); tr[q].append(([round(float(x),1) for x in gb],[round(float(x),2) for x in R['bad'].view(a,m,L,M).mean((1,3))[q]],torch.bincount(torch.where(keep,j+1,0*j).view(a,m)[q],minlength=L+1).tolist()))
    for q in range(a): print('  ',P[q],tr[q],flush=True)
    return torch.stack((U.view(a,m,G,35),UB.view(a,m,G,35)),1).flatten(0,1)
O1={}
def OO1(k):
    """only for the forward kinematics of ctx"""
    if 0 not in O1: O1[0]=TTC(1)
    return O1[0]
it,L,M=map(int,sys.argv[6].split()); S=sys.argv[7:]; B=int(os.environ.get('AB','6'))
if 'none' in S: S.remove('none'); judge(['none'],torch.zeros(1,m,G,35,device=D),1e-9,0)
for s in range(0,len(S),B):
    P=[dict(q.split('=') for q in x.split(',')) for x in S[s:s+B]]; CNT[0]=0; t=sync(); U=gn(it,L,M,P); t=sync()-t; judge([f'{it} {L} {M}: '+x+y for x in S[s:s+B] for y in ('',' best')],U,2*t,2*CNT[0])
print('JOB_OK')