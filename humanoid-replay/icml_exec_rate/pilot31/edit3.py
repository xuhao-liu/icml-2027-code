"""The editor. Whole replays of candidate commands -> error vectors of all windows -> one joint damped least-squares step for all knots, repeated.
usage: edit.py first m T out resp "it L M" setting ...    several settings run side by side (they share it, L, M, sg, wh, chk, nb, fx)
setting (key=value,..):
 lam a/b/c  dampings of the L candidates;  cj, cxy, crot  damping factors of joints, horizontal coordinates, height and rotation;  r  clip of the step (rms units per knot)
 wl, wg     weights of the start-reset and of the global error;  irl  exponent of the row weights 1/|error|;  mb=1  fallen replays and windows do not count
 upd        >0: Bayes update of the response with all replays of the motion so far, value = noise-to-prior ratio
 sg, wh     sg>1: a round cuts the replay into sg pieces that run side by side from the states of the round before; the last wh rounds are whole replays
 chk, nb    motions with a fall among the replays that support the choice: last command, unedited command and the nb best ones are replayed chk times;  fx  random edits before the fall for motions that still fall
env: SRC motions, TRK=h second tracker, AB settings per batch, RP replays of the judge, SAVE=1, M0 replays of the first command, U0F/U0K start command, SEED"""
import sys; _A=sys.argv; sys.argv=['x']; from core5 import *; sys.argv=_A
class Editor(Ed):
    def pieces(s,n,V,cand,Sg,ST,tgt,seed,noise=1e-3):
        """n replays, each cut into Sg pieces that run side by side. cand [n]: row of the states ST; tgt [n,Sg,2] horizontal offset at the start of every piece. Pieces are not joined: the end of one is the start of the next one in the following round; returns the same dict as a whole replay and the end states"""
        t=sync(); Q,T,W,G=s.Q,s.T,s.W,s.G; Kw=-(-W//Sg); Kl=2*Kw; N=n*Sg; o=s.OO.get(N)
        if o is None: s.OO.clear(); torch.cuda.empty_cache(); o=s.OO[N]=TTC(N)
        o.g.manual_seed(seed); mid=(s.clip[cand]).repeat_interleave(Sg); ps=torch.arange(Sg,device=D).repeat(n); z=20*Kw*ps; first=ps==0; ii=cand.repeat_interleave(Sg)*Sg+ps; pad=torch.cat((V,V[:,-1:].expand(-1,Kl+8,-1)),1).repeat_interleave(Sg,0); kn=(2*Kw*ps)[:,None]+torch.arange(Kl+4,device=D); an=torch.arange(N,device=D); U=pad[an[:,None],kn].clone(); off=torch.zeros(N,Kl+4,3,device=D); fl=lambda v:v.flatten(0,1)[ii].clone(); p0,p1,p2=[fl(ST[k]) for k in ('p0','p1','p2')]; off+=p0[:,None]; off[:,1:]+=p1[:,None]; off[:,2:]+=p2[:,None]; U[...,[0,1,5]]+=off
        S={k:(fl(v) if k!='C' else {a:fl(b) for a,b in v.items()}) for k,v in ST.items() if k[0]!='p'}; zc=z.clamp(max=T-1); S['qp'][:,:2]=torch.where(first[:,None],S['qp'][:,:2],Q[mid,zc,:2]+tgt.flatten(0,1)); q0=torch.where(first[:,None],Q[mid,0],S['qp']); XX=[]; Qs=[q0]; Vs=[torch.where(first[:,None],torch.zeros_like(S['qv']),torch.nan_to_num(S['qv']).clamp(-50,50))]; sat=[]; bads=[]; bad=torch.zeros(N,dtype=torch.bool,device=D); g,gy=s.g,s.gy
        for b in range(Kl):
            cmd,ref=o.window(Q,mid,z+KN*b,KN+LA,U[:,b:b+3]); _,S,X=o.run(cmd,ref,KN,S,an,first if b==0 else torch.zeros_like(first),keep=KN,noise=noise if b==0 else 0.); XX.append(X); Qs.append(S['qp'].clone()); Vs.append(torch.nan_to_num(S['qv']).clamp(-50,50)); k=b+1; bads.append(bad.clone()); bad=bad|(((X[:,:,2]-ref[:,1:KN+1,2]).abs()>.25)|((q2m(X[:,:,3:7])[...,2,:]*q2m(ref[:,1:KN+1,3:7])[...,2,:]).sum(-1)<np.cos(1.))).any(1); sh=torch.zeros(N,3,device=D)
            if gy: dy=yaw(X[:,-1,3:7])-yaw(ref[:,KN,3:7]); sh[:,2]=(-gy*(torch.atan2(dy.sin(),dy.cos())+off[:,k+1,2]-off[:,k,2])).clamp(-.15,.15)
            x=-g*(X[:,-1,:2]-ref[:,KN,:2]+off[:,k+1,:2]-off[:,k,:2]); sat.append((x.abs()<.15).float()); sh[:,:2]=x.clamp(-.15,.15); U[:,k+2:][...,[0,1,5]]+=sh[:,None]; off[:,k+2:]+=sh[:,None]
        v3=lambda x:x.view(n,Sg,*x.shape[1:]); X=v3(torch.cat(XX,1)); q0=v3(q0); of=v3(off); cu=torch.zeros(n,Sg,3,device=D)
        for k in range(1,Sg):
            cu[:,k,:2]=cu[:,k-1,:2]+of[:,k-1,Kl,:2]-of[:,k,0,:2]   # horizontal shifts: continuous; yaw: as executed
        zE=(z+20*Kw).clamp(max=T-1); po=v3(torch.nan_to_num(S['qp'][:,:2])-Q[mid,zE,:2]).clamp(-3,3); X=torch.cat((q0[:,:1,None][:,0],X.flatten(1,2)),1)[:,:T]; R_=Q[s.clip[cand]]; K=s.kcount
        oa=(of[:,:,:Kl]+cu[:,:,None]).flatten(1,2); oa=torch.cat((oa,(of[:,-1,Kl:]+cu[:,-1,None])),1); oa=torch.cat((oa,oa[:,-1:].expand(-1,max(0,G-oa.shape[1]),-1)),1)[:,:G]; Ue=V.clone(); Ue[...,[0,1,5]]+=oa
        q_=v3(torch.stack(Qs,1)); q_=torch.cat((q_[:,:,:Kl].flatten(1,2),q_[:,-1,Kl:]),1); v_=v3(torch.stack(Vs,1)); v_=torch.cat((v_[:,:,:Kl].flatten(1,2),v_[:,-1,Kl:]),1); sa=v3(torch.stack(sat,1)).flatten(1,2); bw=torch.stack(bads[2::2]+[bad],1).float(); bw=v3(bw).flatten(1,2)[:,:W]; dp=[]
        for i in range(0,n,64): f=slice(0,T,2); a,r=X[i:i+64,f],R_[i:i+64,f]; dp.append((o.pts(a.reshape(-1,36))-o.pts(r.reshape(-1,36))).view(len(a),-1,14,3))
        E=torch.cat(dp); ro=X[:,::2,:2]-R_[:,::2,:2]; el=E.clone(); el[...,:2]-=ro[:,:,None]; bp=v3(bad); R=dict(E=E[:,::2].clamp(-3,3),off=(X[:,::KN,:2]-R_[:,::KN,:2]).clamp(-3,3),q=q_,v=v_,U=Ue,glob=100*E[:,1:].norm(dim=-1).mean((1,2)),loc=100*el[:,1:].norm(dim=-1).mean((1,2)),bad=bp.any(1).float(),badw=bw,sat=sa[:,:s.kcount],Fb=oa)
        end={k:(v3(v) if k!='C' else {a:v3(b) for a,b in v.items()}) for k,v in S.items()}; end['po']=po; end['p0']=of[:,:,Kl]; end['p1']=of[:,:,Kl+1]-of[:,:,Kl]; end['p2']=of[:,:,Kl+2]-of[:,:,Kl+1]; s.t['sim']+=sync()-t; return R,end,bp
    def states(s,R,Sg,n):
        """states at the starts of the pieces from whole replays that were held (n robots)"""
        Kw=-(-s.W//Sg); w=[Kw*k for k in range(1,Sg)]; L=R['ST']; f=lambda get:torch.stack([get(L[w[0]-1])]+[get(L[k-1]) for k in w],1); ST={k:f(lambda x:x[k]) for k in ('qp','qv','wsa','last')}; ST['C']={a:f(lambda x:x['C'][a]) for a in L[0]['C']}; return ST
    def edit(s,it,L,M,P,verbose=True,U0=None,M0=None,seed=100):
        a=len(P); m,W,G=s.m,s.W,s.G; am=a*m; col=lambda k,d:torch.tensor([float(p.get(k,d)) for p in P],device=D).repeat_interleave(m); lams=torch.tensor([[float(v) for v in p['lam'].split('/')] for p in P],device=D).repeat_interleave(m,0); assert lams.shape[1]==L; seed=int(os.environ.get('SEED') or seed)
        wl,wg,r,upd,irl,mb,rej,dn,mn=[col(k,d) for k,d in (('wl',1),('wg',3),('r',.5),('upd',3),('irl',1),('mb',1),('rej',1),('dn',1),('mn',.01))]; fz,oz,tl,up_=[col(k,d) for k,d in (('fz',0),('oz',.1),('tl',1),('up',4))]; cw=torch.ones(am,35,device=D); cw[:,:2]=col('cxy',1)[:,None]; cw[:,2:6]=col('crot',1)[:,None]; cw[:,6:]=col('cj',1)[:,None]; g_=lambda k,d:int(P[0].get(k,d)); Sg,wh,chk,nb,fx=g_('sg',1),g_('wh',1),g_('chk',8),g_('nb',4),g_('fx',0)
        s.clip=clip=torch.arange(m,device=D).repeat(a); s.kcount=len(range(0,s.T-1,KN)); hh=s.h[clip]; ar=torch.arange(am,device=D); arw=ar[:,None]; gen=torch.Generator(device=D).manual_seed(7+seed); kn=torch.arange(G,device=D); wk=(kn//2).clamp(max=W-1)
        def av(x,bw): w_=1-bw*mb[:,None,None]; w_=torch.where(w_.sum(1,keepdim=True)>0,w_,torch.ones_like(w_)); return (x*w_[...,None]).sum(1)/w_.sum(1)[...,None]   # fallen replays are left out
        def look(R,sel,M): e,o,c=s.lin(R,sel[:,None].expand(-1,W),M,hh); bw=c['bw']; c['bw']=bw.mean(1); return av(e,bw),av(o,bw),c
        U=torch.zeros(am,G,35,device=D) if U0 is None else U0.clone(); M0=M0 or int(os.environ.get('M0') or max(2,M)); seg=Sg>1; R=s.sims(clip.repeat_interleave(M0),U.repeat_interleave(M0,0),seed,hold=ar*M0 if seg else None); tot=s.wsc(R).view(am,M0).mean(1); s0=tot.clone(); e,o,c=look(R,ar*M0,M0); H=[(R['U'].view(am,M0,G,35),s.allerr(R,hh,am),1-R['badw'].view(am,M0,W),R['Fb'].view(am,M0,G,3),R['off'][:,s.kw].view(am,M0,W,2),U[:,None].expand(-1,M0,-1,-1))]; mu=torch.ones(am,device=D); BS,BU,BF,BN=[tot],[U],[R['bad'].view(am,M0).mean(1)],[M0]; tr=[R['glob'].view(a,m,M0).mean(2).log().mean(1).exp().tolist()]; info=[]
        if seg: ST=s.states(R,Sg,am); kb=2*-(-W//Sg)*torch.arange(Sg,device=D); F0=R['Fb'].view(am,M0,G,3)[:,0]; F0=torch.cat((F0,F0[:,-1:].expand(-1,4,-1)),1); ST['po']=o[:,(kb//2).clamp(max=W-1)].clone(); ST['p0'],ST['p1'],ST['p2']=F0[:,kb],F0[:,kb+1]-F0[:,kb],F0[:,kb+2]-F0[:,kb+1]; ST['p0'][:,0]=0.; ST['p1'][:,0]=0.; ST['p2'][:,0]=0.
        for i in range(it):
            X,dE,dO=[],[],[]; t=sync()
            for x in range(0,am,10):
                ix=ar[x:x+10]; k=len(ix); cc={q:v[ix] for q,v in c.items()}; A=s.response(cc,clip[ix]); ef,of=e[ix],o[ix]; FZ=float(fz[ix].max())>0
                if float(upd[ix].max())>0: # in-motion update of the response; what the run-time feedback decided inside a window is a reaction, not a cause (endo)
                    xh,eh,hw,fh=[torch.cat([u[j][ix] for u in H],1) for j in range(4)]; hw=hw.transpose(1,2)[...,None]; N=xh.shape[1]; rp=lambda v:v.repeat_interleave(N,0); f=s.feats(((xh-cc['Um'][:,None])/SC_).flatten(0,1),rp(hh[ix])).view(k,N,W,280).transpose(1,2)*hw; fe=s.endo((fh-cc['Fm'][:,None]).flatten(0,1),rp(hh[ix])).view(k,N,W,280).transpose(1,2)*hw; f=f-fe
                    if FZ: Kz=f@f.transpose(2,3)+fz[ix][:,None,None,None]*torch.eye(N,device=D); w_=torch.linalg.solve(Kz,hw); sw=(hw*w_).sum(2); z_=eh.transpose(1,2)*hw-(f+fe)@A; ez=(w_*z_).sum(2)/sw.clamp(min=1e-9); ef=torch.where(sw>1e-6,ez,ef)
                    de=(eh-ef[:,None]).transpose(1,2)*hw-fe@A; up=upd[ix][:,None,None,None]; A=A+(up>0).float()*(f.transpose(2,3)@torch.linalg.solve(f@f.transpose(2,3)+torch.where(up>0,up,torch.ones_like(up))*torch.eye(N,device=D),de-f@A)); del f,de,fe
                s.L.build(A,hh[ix],cc['sat'])
                if FZ: b_=s.L.predict((torch.cat([u[5][ix] for u in H],1)-U[ix][:,None])/SC_)[1]; ob=torch.cat([u[4][ix] for u in H],1); wo_=hw[...,0].transpose(1,2)/(1+b_.square().sum(3)/oz[ix][:,None,None]**2); so_=wo_.sum(1); oz_=((ob-b_)*wo_[...,None]).sum(1)/so_.clamp(min=1e-9)[...,None]; of=torch.where(so_[...,None]>1e-6,oz_,of)
                rl,rg=s.L.robust(ef,of,irl[ix]); gd=(1-mb[ix][:,None]*(cc['bw']>.99).float())[:,:,None]; HH,gg=s.L.normal(ef,of,wl[ix][:,None,None]*rl*gd,wg[ix][:,None,None]*rg*gd); y=s.L.solve(HH,gg,(lams[ix]*mu[ix][:,None])[:,:,None].expand(-1,-1,G),cw[ix]); rr=r[ix][:,None,None,None]; sh=y.square().mean(3,keepdim=True).sqrt(); y=y*torch.where(rr>0,rr/torch.maximum(sh,rr.clamp(min=1e-9)),torch.ones_like(sh)); a_,b_=s.L.predict(y); X.append(y); dO.append(b_)
            X,dO=torch.cat(X),torch.cat(dO); s.t['solve']+=sync()-t; V=(U[:,None]+X*SC_)[:,:,None].expand(-1,-1,M,-1,-1).flatten(0,2); n=am*L*M; ps=seg and i<it-wh; cand=ar.repeat_interleave(L*M); ne=seg and i<it-1
            if ps: tg=ST['po'][:,None]+dO[:,:,(kb//2).clamp(max=W-1)]; R,end,bp=s.pieces(n,V,cand,Sg,ST,tg.repeat_interleave(M,1).flatten(0,1),seed+1+i)
            else: R=s.sims(clip[cand],V,seed+1+i,hold=(arw*L*M+torch.arange(L,device=D)*M).flatten() if ne and i+1<it-wh else None)
            tot=s.wsc(R).view(am,L,M).mean(2); fl=R['bad'].view(am,L,M).mean(2); BS+=list(tot.unbind(1)); BU+=[U+X[:,l]*SC_ for l in range(L)]; BF+=list(fl.unbind(1)); BN+=[M]*L; v,j=tot.min(1); keep=(v<s0*tl)|(rej==0); s0=torch.where(keep,v,s0); en,on,cn=look(R,ar*L*M+j*M,M); H.append((R['U'].view(am,L*M,G,35),s.allerr(R,hh,am),1-R['badw'].view(am,L*M,W),R['Fb'].view(am,L*M,G,3),R['off'][:,s.kw].view(am,L*M,W,2),V.view(am,L*M,G,35))); w=lambda x,y:torch.where(keep.view(-1,*[1]*(x.dim()-1)),x,y); U=w(U+X[ar,j]*SC_,U); e,o=w(en,e),w(on,o); c={k:w(cn[k],c[k]) for k in c}; mu=torch.where(keep,mu*dn,up_*mu); mu=torch.minimum(torch.maximum(mu,mn),torch.full_like(mu,1e4))
            if ps and i+1<it-wh: # the end of a piece is the start of the next one
                rb=ar*L*M+j*M; good=keep[:,None]&~bp[rb]; good=torch.cat((torch.zeros_like(good[:,:1]),good[:,:-1]),1); upd_=lambda new,old:torch.where(good.view(am,Sg,*[1]*(old.dim()-2)),torch.cat((new[rb][:,:1],new[rb][:,:-1]),1),old); ST={k:(upd_(end[k],v) if k!='C' else {q:upd_(end['C'][q],z_) for q,z_ in v.items()}) for k,v in ST.items()}
            info.append((R['glob'].view(a,m,L,M).mean(3).log().mean(1).exp().tolist(),fl.view(a,m,L).mean(1).tolist(),[torch.bincount(torch.where(keep,j+1,0*j).view(a,-1)[q],minlength=L+1).tolist() for q in range(a)]))
        if verbose:
            for q in range(a): print('  ',P[q],round(tr[0][q],1),' '.join('/'.join(f'{v:.1f}' for v in x[0][q])+'('+'/'.join(f'{100*v:.0f}' for v in x[1][q])+')'+str(x[2][q]) for x in info),flush=True)
        BS,BU,BF=torch.stack(BS,1),torch.stack(BU,1),torch.stack(BF,1); BN=torch.tensor(BN,device=D).float()[None].expand(am,-1); wo=torch.ones(1+L*it,dtype=torch.bool,device=D)
        if seg: wo[1:1+L*(it-wh)]=False                     # only whole replays count for the choice
        BS=torch.where(wo[None],BS,torch.full_like(BS,9e8)); b=BS.argmin(1); UB=BU[ar,b].clone()
        if chk:
            fr_=torch.cat((BF[:,:1],BF[:,1:].view(am,it,L).mean(2)),1); rd=lambda i_:torch.where(i_==0,0*i_,(i_-1)//L+1); risk=(fr_[:,-1]>0)|(fr_[ar,rd(b)]>0); ri=torch.nonzero(risk)[:,0]
            if len(ri):
                bs=BS.clone(); bs[:,0]=9e9; t3=torch.cat((torch.zeros(len(ri),1,dtype=torch.long,device=D),bs.topk(nb,1,largest=False).indices[ri]),1); C=torch.cat((U[ri][:,None],BU[ri[:,None],t3]),1); k,nc=len(ri),nb+2; R=s.sims(clip[ri].repeat_interleave(nc*chk),C.repeat_interleave(chk,1).flatten(0,1),seed+77); y=s.wsc(R).view(k,nc,chk).mean(2); f_=R['bad'].view(k,nc,chk).mean(2); n_=BN[ri[:,None],t3]*(BS[ri[:,None],t3]<9e7); y[:,1:]=(y[:,1:]*chk+BS[ri[:,None],t3].clamp(max=9e7)*n_)/(chk+n_); f_[:,1:]=(f_[:,1:]*chk+BF[ri[:,None],t3]*n_)/(chk+n_); j=y.argmin(1); q_=torch.arange(k,device=D); UB[ri]=C[q_,j]; fr=f_[q_,j]
                if verbose: print('   risky',k,'choice (last, unedited, best, 2nd, ..)',torch.bincount(j,minlength=nc).tolist(),'fall rate',round(float(fr.mean()),3),'of the unedited',round(float(f_[:,1].mean()),3),flush=True)
                hi=torch.nonzero(fr>=.4)[:,0]
                if fx and len(hi):
                    rh=ri[hi]; k=len(hi); bw_=R['badw'].view(len(ri),nc,chk,W)[hi,j[hi]]; fw=torch.where(bw_.amax(2)>0,bw_.argmax(2),torch.full_like(bw_[:,:,0],W-1).long()).float().median(1).values.long(); C0=UB[rh]; ms=((kn[None]<=2*fw[:,None]+2)&(kn[None]>=2*fw[:,None]-14)).float(); sz=torch.tensor([.15,.3,.6],device=D)[torch.arange(fx,device=D)%3]; Z=torch.randn(k,fx,G,35,device=D,generator=gen)*sz[None,:,None,None]*ms[:,None,:,None]; C=C0[:,None]+Z*SC_; R=s.sims(clip[rh].repeat_interleave(fx),C.flatten(0,1),seed+78); t3=s.wsc(R).view(k,fx).topk(3,1,largest=False).indices; C=C[torch.arange(k,device=D)[:,None],t3]; R2=s.sims(clip[rh].repeat_interleave(3*chk),C.repeat_interleave(chk,1).flatten(0,1),seed+79); y2=s.wsc(R2).view(k,3,chk).mean(2); f2=R2['bad'].view(k,3,chk).mean(2); j2=y2.argmin(1); q2=torch.arange(k,device=D); g2=f2[q2,j2]<fr[hi]-.2; UB[rh]=torch.where(g2[:,None,None],C[q2,j2],C0)
                    if verbose: print('   repair: motions',k,'fall rate before',[round(float(v),2) for v in fr[hi]],'after',[round(float(v),2) for v in torch.where(g2,f2[q2,j2],fr[hi])],flush=True)
        return U.view(a,m,G,35),UB.view(a,m,G,35)
if __name__=='__main__':
    first,m,T=map(int,_A[1:4]); out=_A[4]; resp=_A[5]; it,L,M=map(int,_A[6].split()); S=_A[7:]; Q=other(os.environ['SRC'],first,m,T); Q=ema(Q) if HG else Q; m=len(Q); f_=out+'.json'; R_=json.load(open(f_)) if os.path.exists(f_) else {}; B=int(os.environ.get('AB','6')); RP=int(os.environ.get('RP','16')); E=Editor(Q,resp); u0=os.environ.get('U0F'); both=os.environ.get('LAST')
    if 'none' in S: S.remove('none'); R_.update(judge(Q,['none'],torch.zeros(1,m,E.G,35,device=D),[0.],[0],RP)); json.dump(R_,open(f_,'w'))
    for i in range(0,len(S),B):
        P=[dict(q.split('=') for q in x.split(',')) for x in S[i:i+B]]; a=len(P); CNT[0]=0; E.t=dict(sim=0.,solve=0.); t=sync(); U,UB=E.edit(it,L,M,P,U0=torch.load(u0)[os.environ['U0K'].replace('_',' ')].to(D).float().repeat(a,1,1) if u0 else None); t=sync()-t; E.OO.clear(); torch.cuda.empty_cache(); print('   time',{k:round(v,1) for k,v in E.t.items()},round(t,1)); st=CNT[0]; nm=[f'{it} {L} {M}: '+x for x in S[i:i+B]]; UU=UB
        if both: nm+=[x+' last' for x in nm]; UU=torch.cat((UB,U))
        k=len(nm)//a; R_.update(judge(Q,nm,UU,[t/a]*k*a,[st/a]*k*a,RP)); json.dump(R_,open(f_,'w'))
        if os.environ.get('SAVE'): torch.save({x:u.half().cpu() for x,u in zip(nm,UU)},f'{out}_{i}.pt')
    print('JOB_OK')