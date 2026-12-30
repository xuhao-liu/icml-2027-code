"""editors on whole replays, several settings side by side in one simulator batch. usage: core.py first m T out resp "iters L M" setting ...   (all settings of a call share iterations, candidates L, replays per candidate M)
setting: comma list key=value.  lam: dampings a/b/c (L of them; inf = no step); wg weight of the global error; wl of the start-reset error; r clip of the step (rms units per knot); mult: damping factor after a rejected candidate, dec after an accepted one
al: weight of the new measurement in the running estimate of the error (1 = only the last replays); upd: >0 Bayes update of the response with all replays of the motion so far, value = noise-to-prior ratio; cxy, crot, cj: damping factors of the horizontal, height/rotation and joint coordinates; np: short dithered runs per window and round from the states of the replay (ps, px: their size for all, horizontal coordinates; pu: noise-to-prior ratio); sp, sxy: dither of the replays (units; other, horizontal coordinates); hd: weight of older replays per iteration in the update of the response; irl: exponent of the row weights 1/|error| (1 = the reported mean distance instead of squares); mb=1: fallen replays and windows do not count
bk: windows per block that chooses its candidate (0 = whole motion); rej=1: a block keeps its old command if no candidate scores better; chk: replays for the final choice between the last command and the best ones seen"""
from lin import *
from dim_src import other
from tr2 import load2
if __name__=='__main__':
    first,m,T=map(int,sys.argv[1:4]); out=sys.argv[4]; resp=sys.argv[5]
HG=os.environ.get('TRK')=='h'
if HG:
    from hg import HTTC,ema
    TTC=HTTC
CNT=[0]; base_=TTC.run
def run_(s,cmd,ref,H,*a,**k): CNT[0]+=H*s.n; return base_(s,cmd,ref,H,*a,**k)
TTC.run=run_
def sync(): torch.cuda.synchronize(); return time.time()
def zm(x):
    """dithers of the M replays of a candidate with mean zero, so that the mean error belongs to the candidate itself"""
    return x if x.shape[2]==1 else (x-x.mean(2,keepdim=True))*(x.shape[2]/(x.shape[2]-1))**.5
class Ed:
    def __init__(s,Q,resp,g=None,gy=None):
        s.Q,s.m,s.T=Q,len(Q),Q.shape[1]; s.g,s.gy=((.25,0.) if HG else (.8,.3)) if g is None else (g,gy); s.L=Lin(s.T,0. if os.environ.get('NOFB') else s.g); s.W,s.G,s.kw=s.L.W,s.L.G,s.L.kw; s.n2=load2(resp) if isinstance(resp,str) and os.path.basename(resp)[:2]=='r2' else None; s.rp=None if s.n2 or resp is None else JR(resp) if isinstance(resp,str) else resp; s.h=head(Q[:,20*torch.arange(s.W,device=D)]); s.OO={}; s.fk=TTC(1); s.t=dict(sim=0.,solve=0.)
    def sims(s,mid,U,seed,noise=1e-3,hold=None):
        n=len(mid)
        if n not in s.OO: s.OO.clear(); torch.cuda.empty_cache(); s.OO[n]=TTC(n)
        t=sync(); R=sim(s.OO[n],s.Q,mid,U,s.g,s.gy,seed,noise,hold); R['Fb']=(R['U']-U[:,:s.G])[...,[0,1,5]]; s.t['sim']+=sync()-t; return R
    def wsc(s,R): return R['glob']+3*R['loc']+500*R['bad']
    def wsw(s,R):
        """score of every window [n,W]: global + 3 local error in cm over its 20 frames, + 500 once fallen"""
        E=R['E'][:,1:]; lo=E.clone(); lo[...,:2]-=E[...,:2].mean(2,keepdim=True); y=100*(E.norm(dim=-1).mean(2)+3*lo.norm(dim=-1).mean(2)); F=y.shape[1]; w_=(torch.arange(F,device=D)//5).clamp(max=s.W-1); return torch.zeros(len(E),s.W,device=D).index_add_(1,w_,y)/torch.bincount(w_,minlength=s.W)+500*R['badw']
    def lin(s,R,sel,M,hh):
        """error vectors and offsets of M replays [k,M,W,..] and state of one replay; sel [k,W]: robot that supplies every window"""
        k,W,G=len(sel),s.W,s.G; wi=torch.arange(M,device=D)[None,:,None]; ix=sel[:,None]+wi; F=R['E'].shape[1]; fr=(5*torch.arange(W,device=D)[:,None]+torch.arange(1,11,device=D)).clamp(max=F-1); e=R['E'][ix[...,None],fr[None,None]].clone(); o=R['off'][ix,s.kw[None,None]]; e[...,:2]-=o[:,:,:,None,None]; hx,hy=hh[:,None,:,0,None,None],hh[:,None,:,1,None,None]; e=(torch.stack((hx*e[...,0]+hy*e[...,1],-hy*e[...,0]+hx*e[...,1],e[...,2]),-1)*SQ).view(k,M,W,420)
        kn=torch.arange(G,device=D); wk=(kn//2).clamp(max=W-1); ks=torch.arange(R['sat'].shape[1],device=D); return e,o,dict(e0=e[:,0],Um=R['U'][sel[:,wk,None]+torch.arange(M,device=D),kn[None,:,None]].mean(2),Fm=R['Fb'][sel[:,wk,None]+torch.arange(M,device=D),kn[None,:,None]].mean(2),bw=R['badw'][ix,torch.arange(W,device=D)[None,None]],q=R['q'][sel,s.kw[None]],v=R['v'][sel,s.kw[None]],U=R['U'][sel[:,wk],kn[None]],sat=R['sat'][ix[:,:,(ks//2).clamp(max=W-1)],ks[None,None]].mean(1).round())
    def allerr(s,R,hh,k):
        n=len(R['E']); N=n//k; ix=torch.arange(n,device=D)[:,None].expand(-1,s.W); e,_,_=s.lin(R,ix,1,hh.repeat_interleave(N,0)); return e.view(k,N,s.W,420)
    def feats(s,dU,hh):
        """executed edits [n,G,35] in units -> what the windows see [n,W,280], horizontal part relative to the knot at the window start"""
        q=s.L.q.clamp(0,s.G-1); f=dU[:,q]*s.L.ok[None,:,:,None]; f=f.clone(); f[...,:2]=(f[...,:2]-f[:,:,2:3,:2])*s.L.ok[None,:,:,None]; x=f[...,:2]; Rh=s.L.heads(hh); f[...,:2]=torch.einsum('nwab,nwkb->nwka',Rh,x); return f.flatten(2)
    def probe(s,R,h_,clip,hh,N,sg,sx,gen,blk=16384 if HG else 6144):
        """N short runs (40 steps) from the state of a replay at every window start, commands dithered around the one it executed. R: replays with stored states of the robots h_ (one per motion).
        returns inputs [k,W,N,280], start-reset error changes [k,W,N,420] (both centred), zero where the replay had fallen or a run falls"""
        t=sync(); k=len(h_); W=s.W-1; n=k*W*N; st=lambda f:torch.stack([f(x) for x in R['ST'][:W]],1).flatten(0,1); S=dict(qp=st(lambda x:x['qp']),qv=st(lambda x:x['qv']),wsa=st(lambda x:x['wsa']),last=st(lambda x:x['last']),C={a:st(lambda x:x['C'][a]) for a in R['ST'][0]['C']}); ci=clip.repeat_interleave(W); w=(1+torch.arange(W,device=D)).repeat(k); b=2*w; hw=hh[:,1:].flatten(0,1); Rh=s.L.heads(hw); kn=(b[:,None]+torch.arange(6,device=D)).clamp(max=s.G-1); Uw=R['U'][h_].repeat_interleave(W,0)[torch.arange(k*W,device=D)[:,None],kn]
        X=torch.randn(k*W,N,6,35,device=D,generator=gen); X=(X-X.mean(1,keepdim=True))*(N/(N-1))**.5; sc_=torch.cat((sx[:,None].expand(-1,2),sg[:,None].expand(-1,33)),1).repeat_interleave(W,0); X=X*sc_[:,None,None]; m_=blk//N; F=[];Y=[]
        o=s.OP.get(m_*N) if hasattr(s,'OP') else None
        if o is None: s.OP={m_*N:TTC(m_*N)}; o=s.OP[m_*N]
        for a in range(0,k*W,m_):
            j=torch.arange(a,min(a+m_,k*W),device=D); jj=torch.cat((j,j[:1].expand(m_-len(j)))); ii=torch.arange(m_,device=D).repeat_interleave(N); V=(Uw[jj][:,None]+X[jj]*SC_).flatten(0,1); cmd,ref=o.window(s.Q,ci[jj][ii],20*w[jj][ii],40+LA,V); S_={q:(v[jj] if q!='C' else {a_:c_[jj] for a_,c_ in v.items()}) for q,v in S.items()}; _,_,Z=o.run(cmd,ref,40,S_,ii,torch.zeros(len(ii),dtype=torch.bool,device=D)); CNT[0]-=40*N*(m_-len(j)); z=slice(3,40,4); y=Z[:,z]; r=ref[:,1:41][:,z]
            e=(o.pts(y.reshape(-1,36))-o.pts(r.reshape(-1,36))).view(m_,N,10,14,3).clone(); e[...,:2]-=(S_['qp'][:,:2]-ref.view(m_,N,-1,36)[:,0,0,:2])[:,None,None,None]; hx,hy=hw[jj][:,0].view(-1,1,1,1),hw[jj][:,1].view(-1,1,1,1); e=(torch.stack((hx*e[...,0]+hy*e[...,1],-hy*e[...,0]+hx*e[...,1],e[...,2]),-1)*SQ).flatten(2); bad=((Z[...,2]-ref[:,1:41,2]).abs().amax(1).view(m_,N)>.25).float(); x=torch.zeros(m_,N,8,35,device=D); x[:,:,2:]=X[jj]; x[...,:2]=x[...,:2]-X[jj][:,:,:1,:2]; x[:,:,:2,:2]=0; x[...,:2]=torch.einsum('nab,npkb->npka',Rh[jj],x[...,:2].clone()); x=x.flatten(2)*s.L.ok[w[jj]].repeat_interleave(35,1)[:,None].float()
            g=(1-bad)[...,None]; ce=lambda v:(v-(v*g).sum(1,keepdim=True)/g.sum(1,keepdim=True).clamp(min=1))*g; F.append(ce(x)[:len(j)]); Y.append(ce(e.clamp(-3,3))[:len(j)])
        F,Y=torch.cat(F).view(k,W,N,280),torch.cat(Y).view(k,W,N,420); g=1-R['badw'][h_][:,:W].view(k,W,1,1); pad=lambda v:torch.cat((torch.zeros(k,1,*v.shape[2:],device=D),v*g),1); s.t['probe']=s.t.get('probe',0.)+sync()-t; return pad(F),pad(Y)
    def endo(s,FB,hh):
        """part of the executed edits that the run-time feedback decided inside the window: a reaction to the error of the window, not a cause. FB [n,G,3] cumulated shift of x, y, yaw -> [n,W,280]"""
        q=s.L.q; i=torch.minimum(q,s.L.kw[:,None]+2).clamp(0,s.G-1); d=(FB[:,q.clamp(0,s.G-1)]-FB[:,i])*s.L.ok[None,:,:,None]/SC_[[0,1,5]]; f=torch.zeros(*d.shape[:3],35,device=D); f[...,:2]=torch.einsum('nwab,nwkb->nwka',s.L.heads(hh),d[...,:2]); f[...,5]=d[...,2]; return f.flatten(2)
    def response(s,c,clip):
        k=len(clip); W=s.W; x=ctx(s.fk,s.Q[clip],c['U'],torch.arange(k,device=D).repeat_interleave(W),(torch.arange(W,device=D)*20).repeat(k),c['q'].flatten(0,1),c['v'].flatten(0,1))
        if s.n2 is None: return s.rp(x).view(k,W,280,420).clone()
        with torch.no_grad(): return s.n2(torch.cat((x.half().float(),c['e0'].flatten(0,1).half().float()),1)).view(k,W,280,420)/10
    def edit(s,it,L,M,P,verbose=True,U0=None,M0=None,seed=100):
        a=len(P); m,W,G=s.m,s.W,s.G; am=a*m; col=lambda k,d:torch.tensor([float(p.get(k,d)) for p in P],device=D).repeat_interleave(m); lams=torch.tensor([[float(v) for v in p['lam'].split('/')] for p in P],device=D).repeat_interleave(m,0); assert lams.shape[1]==L
        wg,wl,r,mult,dec,al,upd,sp,rej,irl,mb,sxy,hd,ps,px,pu=[col(k,d) for k,d in (('wg',1),('wl',1),('r',0),('mult',4),('dec',1),('al',1),('upd',0),('sp',0),('rej',1),('irl',0),('mb',0),('sxy',0),('hd',1),('ps',.3),('px',.3),('pu',3))]; NP=int(P[0].get('np',0)); pg=torch.Generator(device=D).manual_seed(70+seed); bk=int(P[0].get('bk',0)); chk=int(P[0].get('chk',0)); clip=torch.arange(m,device=D).repeat(a); hh=s.h[clip]; ar=torch.arange(am,device=D); arw=ar[:,None]; wi=torch.arange(W,device=D)[None]; gen=torch.Generator(device=D).manual_seed(7+seed); wb=(torch.arange(W,device=D)//bk).clamp(max=max(W//bk-1,0)) if bk else torch.zeros(W,dtype=torch.long,device=D); nb=int(wb.max())+1; kn=torch.arange(G,device=D); wk=(kn//2).clamp(max=W-1)
        cw=torch.ones(am,35,device=D); cw[:,:2]=col('cxy',1)[:,None]; cw[:,2:6]=col('crot',1)[:,None]; cw[:,6:]=col('cj',1)[:,None]
        def av(x,bw):
            """mean over the replays; with mb=1 fallen replays are left out of a window (all fallen: plain mean, and the window gets weight 0)"""
            w_=1-bw*mb[:,None,None]; w_=torch.where(w_.sum(1,keepdim=True)>0,w_,torch.ones_like(w_)); return (x*w_[...,None]).sum(1)/w_.sum(1)[...,None]
        blk=lambda sw:torch.zeros(*sw.shape[:-1],nb,device=D).index_add_(-1,wb,sw)/torch.bincount(wb)
        U=torch.zeros(am,G,35,device=D) if U0 is None else U0.clone(); M0=M0 or int(os.environ.get('M0') or max(2,M)); R=s.sims(clip.repeat_interleave(M0),U.repeat_interleave(M0,0),seed,hold=ar*M0 if NP else None); tot=s.wsc(R).view(am,M0).mean(1); s0=blk(s.wsw(R).view(am,M0,W).mean(1)); e,o,c=s.lin(R,(ar*M0)[:,None].expand(-1,W),M0,hh); H=[(R['U'].view(am,M0,G,35),e,1-c['bw'],0,R['Fb'].view(am,M0,G,3))] if float(upd.max()) else None; e,o=av(e,c['bw']),av(o,c['bw']); c['bw']=c['bw'].mean(1); mu=torch.ones(am,W,device=D); BS=[tot]; BU=[U]; BF=[R['bad'].view(am,M0).mean(1)]; BN=[torch.full((am,),float(M0),device=D)]; tr=[[round(float(v),1) for v in R['glob'].view(a,m,M0).mean(2).log().mean(1).exp()]]; info=[]
        PF=s.probe(R,ar*M0,clip,hh,NP,ps,px,pg) if NP else None
        for i in range(it):
            X=[];dE=[];dO=[]; t=sync()
            for x in range(0,am,10):
                ix=ar[x:x+10]; k=len(ix); cc={q:v[ix] for q,v in c.items()}; A=s.response(cc,clip[ix])
                if H is not None:
                    xh=torch.cat([u[0][ix] for u in H],1); eh=torch.cat([u[1][ix] for u in H],1); wh=torch.cat([u[2][ix]*(hd[ix][:,None,None]**(i-u[3])) for u in H],1).transpose(1,2)[...,None]; N=xh.shape[1]; f=s.feats(((xh-cc['Um'][:,None])/SC_).flatten(0,1),hh[ix].repeat_interleave(N,0)).view(k,N,W,280).transpose(1,2)*wh; de=(eh-e[ix][:,None]).transpose(1,2)*wh; fe=s.endo((torch.cat([u[4][ix] for u in H],1)-cc['Fm'][:,None]).flatten(0,1),hh[ix].repeat_interleave(N,0)).view(k,N,W,280).transpose(1,2)*wh; f=f-fe; de=de-fe@A; up=upd[ix][:,None,None,None]; K=f@f.transpose(2,3)+torch.where(up>0,up,torch.ones_like(up))*torch.eye(N,device=D); A=A+(up>0).float()*(f.transpose(2,3)@torch.linalg.solve(K,de-f@A)); del f,de,K
                if NP: f,de=PF[0][ix],PF[1][ix]; A=A+f.transpose(2,3)@torch.linalg.solve(f@f.transpose(2,3)+pu[ix][:,None,None,None]*(ps[ix]**2)[:,None,None,None]*torch.eye(NP,device=D),de-f@A); del f,de
                s.L.build(A,hh[ix],cc['sat']); rl,rg=s.L.robust(e[ix],o[ix],irl[ix]); gd=(1-mb[ix][:,None]*(cc['bw']>.99).float())[:,:,None]; HH,gg=s.L.normal(e[ix],o[ix],wl[ix][:,None,None]*rl*gd,wg[ix][:,None,None]*rg*gd); l_=(lams[ix][:,:,None]*mu[ix][:,None,wk]).clamp(max=1e6); y=s.L.solve(HH,gg,l_,cw[ix])
                y=torch.where(torch.isinf(lams[ix])[:,:,None,None],torch.zeros_like(y),y); rr=r[ix][:,None,None,None]; sh=y.square().mean(3,keepdim=True).sqrt(); y=y*torch.where(rr>0,rr/torch.maximum(sh,rr.clamp(min=1e-9)),torch.ones_like(sh)); a_,b_=s.L.predict(y); X.append(y); dE.append(a_); dO.append(b_)
            X,dE,dO=torch.cat(X),torch.cat(dE),torch.cat(dO); s.t['solve']+=sync()-t
            V=(U[:,None]+X*SC_)[:,:,None].expand(-1,-1,M,-1,-1); V=V+torch.cat((sxy[:,None].expand(-1,2),sp[:,None].expand(-1,33)),1)[:,None,None,None]*zm(torch.randn(am,L,M,G,35,device=D,generator=gen))*SC_ if float(torch.maximum(sp,sxy).max()) else V
            R=s.sims(clip.repeat_interleave(L*M),V.flatten(0,2),seed+1+i,hold=(arw*L*M+torch.arange(L,device=D)*M).flatten() if NP and i<it-1 else None); tot=s.wsc(R).view(am,L,M).mean(2); BS+=[tot[:,l] for l in range(L)]; BU+=[U+X[:,l]*SC_ for l in range(L)]; fl_=R['bad'].view(am,L,M).mean(2); BF+=[fl_[:,l] for l in range(L)]; BN+=[torch.full((am,),float(M),device=D)]*L
            sb=blk(s.wsw(R).view(am,L,M,W).mean(2)); v,jb=sb.min(1); kb=(v<s0)|(rej[:,None]==0); s0=torch.where(kb,v,s0); j=jb[:,wb]; keep=kb[:,wb]; en,on,cn=s.lin(R,arw*L*M+j*M,M,hh)
            if H is not None: H.append((R['U'].view(am,L*M,G,35),s.allerr(R,hh,am),1-R['badw'].view(am,L*M,W),i+1,R['Fb'].view(am,L*M,G,3)))
            pe,po=e+dE[arw,j,wi],o+dO[arw,j,wi]; b_=al[:,None,None]; en=b_*av(en,cn['bw'])+(1-b_)*pe; on=b_*av(on,cn['bw'])+(1-b_)*po; cn['bw']=cn['bw'].mean(1); w=lambda x,y,k_:torch.where(k_.view(*k_.shape,*[1]*(x.dim()-2)),x,y); U=w(U+X[arw,j[:,wk],kn[None]]*SC_,U,keep[:,wk]); e,o=w(en,e,keep),w(on,o,keep); ks=(torch.arange(c['sat'].shape[1],device=D)//2).clamp(max=W-1); c=dict(e0=w(cn['e0'],c['e0'],keep),Um=w(cn['Um'],c['Um'],keep[:,wk]),Fm=w(cn['Fm'],c['Fm'],keep[:,wk]),bw=w(cn['bw'],c['bw'],keep),q=w(cn['q'],c['q'],keep),v=w(cn['v'],c['v'],keep),U=w(cn['U'],c['U'],keep[:,wk]),sat=w(cn['sat'],c['sat'],keep[:,ks])); mu=torch.where(keep,mu*dec[:,None],mu*mult[:,None]).clamp(max=1e4)
            if NP and i<it-1: # new probes where the new command was kept
                R['ST']=[{q:(v.view(am,L,*v.shape[1:])[ar,j[:,0]] if q!='C' else {a_:c_.view(am,L,*c_.shape[1:])[ar,j[:,0]] for a_,c_ in v.items()}) for q,v in x.items()} for x in R['ST']]; pf=s.probe(R,(arw*L*M+j*M)[:,0],clip,hh,NP,ps,px,pg); PF=(w(pf[0],PF[0],keep),w(pf[1],PF[1],keep))
            gb=R['glob'].view(a,m,L,M).mean(3).log().mean(1).exp(); fb=R['bad'].view(a,m,L,M).mean((1,3)); info.append((gb.tolist(),fb.tolist(),[torch.bincount(torch.where(keep,j+1,0*j).view(a,-1)[q],minlength=L+1).tolist() for q in range(a)]))
        if verbose:
            for q in range(a): print('  ',P[q],tr[0][q],' '.join('/'.join(f'{v:.1f}' for v in x[0][q])+'('+'/'.join(f'{100*v:.0f}' for v in x[1][q])+')'+str(x[2][q]) for x in info),flush=True)
        BS,BU,BF,BN=torch.stack(BS,1),torch.stack(BU,1),torch.stack(BF,1),torch.stack(BN,1); ps_=col('fs',0); pr=BF.new_zeros(BF.shape); lo_=0
        for n_ in [1]+[L]*it: pr[:,lo_:lo_+n_]=(BF[:,lo_:lo_+n_]*BN[:,lo_:lo_+n_]).sum(1,keepdim=True)/BN[:,lo_:lo_+n_].sum(1,keepdim=True); lo_+=n_
        ph=(BF*BN+ps_[:,None]*pr)/(BN+ps_[:,None]); BS=BS+500*(ph-BF); b=BS.argmin(1); UB=BU[ar,b]      # fall rate of a command, shrunk towards the rate of its round
        rc=col('rc',0); fx=int(P[0].get('fx',0))
        if chk: # risky motions only (a replay of the rounds of the last or best command fell): last command and the best three, replayed chk times each; the mean over all replays decides
            last=torch.full((am,),1+L*(it-1),device=D); nr=lambda i_:pr[ar,i_]; risk=((nr(last)>0)|(nr(b)>0)) if int(P[0].get('rsk',1)) else torch.ones(am,dtype=torch.bool,device=D); ri=torch.nonzero(risk)[:,0]; s.nrisk=len(ri)
            if len(ri):
                nb_=int(P[0].get('nb',4)); bs_=BS.clone(); bs_[:,0]=9e9; t3=bs_.topk(nb_,1,largest=False).indices[ri]; t3=torch.cat((torch.zeros_like(t3[:,:1]),t3),1); C=torch.cat((U[ri][:,None],BU[ri[:,None],t3]),1); k=len(ri); nc=nb_+2; R=s.sims(clip[ri].repeat_interleave(nc*chk),C.repeat_interleave(chk,1).flatten(0,1),seed+77); y=s.wsc(R).view(k,nc,chk).mean(2); f_=R['bad'].view(k,nc,chk).mean(2); n_=BN[ri[:,None],t3]; y[:,1:]=(y[:,1:]*chk+(BS[ri[:,None],t3]+500*(BF-ph)[ri[:,None],t3])*n_)/(chk+n_); f_[:,1:]=(f_[:,1:]*chk+BF[ri[:,None],t3]*n_)/(chk+n_); j=y.argmin(1); q_=torch.arange(k,device=D); UB[ri]=C[q_,j]; fr=f_[q_,j]
                if verbose: print('   risky',k,'choice (last, unedited, best, 2nd, ..)',torch.bincount(j,minlength=nc).tolist(),'fall rate',round(float(fr.mean()),3),'of the unedited',round(float(f_[:,1].mean()),3),flush=True)
                hi=torch.nonzero(fr>=float(P[0].get('fth',.4)))[:,0]
                if fx and len(hi): # motions that still fall: fx random edits of the knots in the 3.2 s before the usual fall, the best three replayed chk times
                    rh=ri[hi]; k=len(hi); bw_=R['badw'].view(len(ri),nc,chk,W)[hi,j[hi]]; fw=torch.where(bw_.amax(2)>0,bw_.argmax(2),torch.full_like(bw_[:,:,0],W-1).long()).float().median(1).values.long(); C0=UB[rh]; wd=torch.arange(G,device=D)[None]; ms=((wd<=2*fw[:,None]+2)&(wd>=2*fw[:,None]-14)).float(); sz=torch.tensor([.15,.3,.6],device=D)[torch.arange(fx,device=D)%3]; Z=torch.randn(k,fx,G,35,device=D,generator=gen)*sz[None,:,None,None]*ms[:,None,:,None]; Z[...,2:3]*=.5; C=C0[:,None]+Z*SC_; R=s.sims(clip[rh].repeat_interleave(fx),C.flatten(0,1),seed+78); y=s.wsc(R).view(k,fx); t3=y.topk(3,1,largest=False).indices; C=C[torch.arange(k,device=D)[:,None],t3]; R2=s.sims(clip[rh].repeat_interleave(3*chk),C.repeat_interleave(chk,1).flatten(0,1),seed+79); y2=s.wsc(R2).view(k,3,chk).mean(2); f2=R2['bad'].view(k,3,chk).mean(2); j2=y2.argmin(1); q2=torch.arange(k,device=D); g_=f2[q2,j2]<fr[hi]-.2; UB[rh]=torch.where(g_[:,None,None],C[q2,j2],C0)
                    if verbose: print('   repair: motions',k,'before',[round(float(v),2) for v in fr[hi]],'best of random edits',[round(float(v),2) for v in f2[q2,j2]],'random edits that survive',[round(float(v),2) for v in 1-R['bad'].view(k,fx).mean(1)],flush=True)
        return U.view(a,m,G,35),UB.view(a,m,G,35)
def judge(Q,nms,U,t,st,RP=16,g=None,gy=None,seed=4321):
    """U [a,m,G,35] -> dict as in all earlier runs; steps and time per setting"""
    if len(U)>1 and os.environ.get('J1'): return {k:v for i in range(len(U)) for k,v in judge(Q,nms[i:i+1],U[i:i+1],t[i:i+1],st[i:i+1],RP,g,gy,seed).items()}   # one command at a time: the same start noise for every command
    g,gy=((.25,0.) if HG else (.8,.3)) if g is None else (g,gy); a,m=U.shape[:2]; o8=TTC(a*m*RP); v=replay(o8,Q.repeat(a,1,1),U.flatten(0,1),g,R=RP,gy=gy,parts=True,seed=seed); v=[x.reshape(a,m) for x in v]; O={}; W=len(range(0,Q.shape[1]-1,20))
    for i,nm in enumerate(nms):
        w=[x[i] for x in v]; O[nm]=dict(glob=w[0].tolist(),loc=w[1].tolist(),fall=w[2].tolist(),bias=w[3].tolist(),var=w[4].tolist(),t=t[i],steps=st[i]); x=np.log(w[0]); print(f'{nm:64s} | geo {np.exp(x.mean()):6.2f} mean {w[0].mean():6.2f} | local {np.exp(np.log(w[1]).mean()):5.2f} | falls {100*w[2].mean():4.1f}% | offset cm repeatable {max(w[3].mean(),0)**.5:5.1f} replay {w[4].mean()**.5:5.1f} | steps {st[i]/(m*W):6.0f} | s/clip {t[i]/m:.2f}',flush=True)
    del o8; torch.cuda.empty_cache(); return O
if __name__=='__main__':
    Q=other(os.environ['SRC'],first,m,T); Q=ema(Q) if HG else Q; m=len(Q); f_=out+'.json'; R_=json.load(open(f_)) if os.path.exists(f_) else {}; it,L,M=map(int,sys.argv[6].split()); S=sys.argv[7:]; B=int(os.environ.get('AB','6')); E=Ed(Q,resp); RP=int(os.environ.get('RP','16'))
    if 'none' in S: S.remove('none'); R_.update(judge(Q,['none'],torch.zeros(1,m,E.G,35,device=D),[0.],[0]))
    for i in range(0,len(S),B):
        P=[dict(q.split('=') for q in x.split(',')) for x in S[i:i+B]]; a=len(P); CNT[0]=0; E.t=dict(sim=0.,solve=0.); t=sync(); u0=os.environ.get('U0F'); U,UB=E.edit(it,L,M,P,U0=torch.load(u0)[os.environ['U0K'].replace('_',' ')].to(D).float().repeat(a,1,1) if u0 else None); t=sync()-t; E.OO.clear(); torch.cuda.empty_cache(); print('   time',{k:round(v) for k,v in E.t.items()},round(t)); st=CNT[0]; n=[f'{it} {L} {M}: '+x for x in S[i:i+B]]; UU=torch.stack((U,UB),1).flatten(0,1); nm=[x+y for x in n for y in (' last',' best')]; R_.update(judge(Q,nm,UU,[t/a]*2*a,[st/a]*2*a,RP)); json.dump(R_,open(f_,'w'))
        if os.environ.get('SAVE'): torch.save({x:u.half().cpu() for x,u in zip(nm,UU)},f'{out}_{i}.pt')
    print('JOB_OK')