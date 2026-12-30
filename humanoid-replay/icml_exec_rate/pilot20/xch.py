"""offline knowledge against online probes: every arm gets the same start, the same probes and the same damping ladder; only the source of the response differs.
usage: xch.py first m T out stage resp,resp,... P,P,...      stage: 0 = unedited command, k = command after k passes of rj2.pt with the ladder
per arm: share of held-out probe variance explained (40 probes), rms window cost after one joint step (best damping per motion; and per 2 s block), settled start states"""
import os; from rj import *
PM=int(os.environ.get('PM','160')); HO=40; SP=.5; REF=6; LAD=[3e-4,1e-3,3e-3,1e-2,3e-2,1e-1]
first,m,T=map(int,sys.argv[1:4]); out=sys.argv[4]; stage=int(sys.argv[5]); rs=sys.argv[6].split(','); Ps=[int(p) for p in sys.argv[7].split(',')]; Q_=fresh(first,m,T); m=len(Q_); W=len(range(0,T-1,20)); res={}; t0=time.time(); k=1; PC=80; NC=96
o1,oP,oL=TTC(k*W),TTC(k*W*PC),TTC(k*W*NC); prior={r:JR(r) for r in rs}; RHO={'zero':10.}
for ci in range(m):
    Q=Q_[ci:ci+1]; w1=Win(o1,Q,1); G=w1.G; n=W; ar=torch.arange(n,device=D); z1=torch.zeros(n,1,w1.k,35,device=D); g=torch.Generator(device=D).manual_seed(ci+7); U=torch.zeros(1,G,35,device=D)
    if stage: _,U,_=srch7((o1,TTC(k*W*5)),Q,stage,prior.get('rj2.pt') or JR('rj2.pt'),[3e-4,1e-3,3e-3,1e-2,3e-2],block=5,ev=False); torch.cuda.empty_cache()
    def go(w,V,S,k):
        z=torch.zeros(w.m*w.W,1,w.k,35,device=D); w.S=S
        for i in range(k): S0=w.S; c,E=runx(w,V,z)
        return w.S,c[:,0],E[:,0]*WV.sqrt(),S0
    S,c,E,S0=go(w1,U,None,12); c0=c.mean(-1); lf=torch.where(w1.t0==0,ar,ar-1); q,v=S0['qp'][lf].clone(),S0['qv'][lf].clone(); q[0]=Q[0,0]; v[0]=0.; cx=ctx(o1,Q,U,w1.mw,w1.t0,q,v); XP=[];DE=[];OKs=[]
    loc8=lambda X:rotxy(torch.stack([feat8(X,2*j) for j in range(W)],0),w1.h).flatten(2) # [L,G,35] -> [W,L,280]
    for b in range((max(Ps)+HO+PC-1)//PC): wP=Win(oP,Q.repeat_interleave(PC,0),1); X=SP*torch.randn(PC,G,35,device=D,generator=g); _,cP,EP,_=go(wP,U+X*SC_,sub(S,ar.repeat(PC)),REF); XP.append(loc8(X)); DE.append(EP.view(PC,W,420).transpose(0,1)-E[:,None]); OKs.append((score_cost(cP).view(PC,W).T<.3).float())
    XP,DE,OK=torch.cat(XP,1),torch.cat(DE,1),torch.cat(OKs,1)[:,:,None]; XP=XP*OK; DE=DE*OK; Xh,Dh=XP[:,:HO],DE[:,:HO]; n1=OK[:,:HO].sum(1,keepdim=True).clamp(min=1); cen=lambda y:(y-y.sum(1,keepdim=True)/n1)*OK[:,:HO]; vh=cen(Dh).square().sum((1,2)); nb=(W+4)//5; blk=lambda y:torch.nn.functional.pad(y,(0,nb*5-W)).view(*y.shape[:-1],nb,5).sum(-1)
    XS=[];MT=[]
    for r in rs:
        A0=prior[r](cx)
        for P in Ps:
            if P==0 and r=='zero': continue
            best=None
            for rho in ((10.,30.,100.) if P else (1.,)):
                if P: x,y=XP[:,HO:HO+P],DE[:,HO:HO+P]; sc=1.; A=A0+x.transpose(1,2)@torch.linalg.solve(x@x.transpose(1,2)+rho*torch.eye(P,device=D),y-x@A0)
                else: A=A0
                eh=cen(Dh-Xh@A).square().sum((1,2)); sh=1-float(eh.sum()/vh.sum())
                if best is None or sh>best[0]: best=(sh,A,rho,eh) # ridge picked on the same held-out probes for every arm
            sh,A,rho,eh=best; HH,gg=asm(A,E,w1.h,W,G); XS.append(torch.stack([solve(HH,gg,l) for l in LAD],1).view(len(LAD),G,35)); MT.append((r,P,sh,rho,float(eh.sum())))
    XA=torch.cat(XS); cm=[]
    for b in range(0,len(XA),NC): x=XA[b:b+NC]; h=len(x); x=torch.cat((x,x[:1].expand(NC-h,-1,-1))); wL=Win(oL,Q.repeat_interleave(NC,0),1); cm.append(go(wL,U+x*SC_,sub(S,ar.repeat(NC)),REF+2)[1].mean(-1).view(NC,W)[:h])
    cm=torch.cat(cm).view(len(MT),len(LAD),W)
    for (r,P,sh,rho,eh),y in zip(MT,cm): full_=torch.cat((c0[None],y)); res.setdefault((r,P),[]).append(dict(share=sh,eh=eh,vh=float(vh.sum()),rho=rho,c0=float(c0.mean()),one=float(y.mean(1).min()),lad=y.mean(1).tolist(),blk=float(blk(full_).min(0).values.sum()/W)))
    torch.save(res,out+'.pt'); print(ci,f's {time.time()-t0:.0f}',flush=True)
    if ci in (m//2-1,m-1):
        print(f'stage {stage}: start rms {100*np.mean([x["c0"] for x in next(iter(res.values()))])**.5:.2f} cm; response from | probes | explained share | rms after one step (one damping per motion, per block)')
        for (r,P),L_ in res.items(): print(f'  {r:10s} {P:4d}  {1-sum(x["eh"] for x in L_)/sum(x["vh"] for x in L_):.3f}   {100*np.mean([x["one"] for x in L_])**.5:.2f}  {100*np.mean([x["blk"] for x in L_])**.5:.2f}   ridge {np.median([x["rho"] for x in L_]):.0f}',flush=True)
print('JOB_OK')
