"""edit7: edit6 with margins to a fall, see mk7.py. edit5 with pooled statistics per command (one candidate per round, whole replays only).
rf   a failed round is followed by M more replays of the current command, as long as it has fewer than rf replays (0 = never)
kp   commands are compared by mean score + kp * sd / sqrt(number of replays), sd = pooled sd of the motion between replays of one command
cf   the last cf rounds replay the current command only (whichever is current after every one of them)
js   positive-part James-Stein factor on the errors of every window, 1-js*v/(n|e|^2), v = variance between replays of one command (pooled over all commands so far and three windows)
uu   1: damping is raised only by a failure of a step from a command with at least uu*M replays
rest as in edit5 (lam, up, dn, mn, r, upd, irl, wl, wg, mb, chk, nb)"""
import sys; src=open('/data/private/user8/opensource/icml_exec_rate/pilot31/edit5.py').read(); a_="if __name__=='__main__':"; assert src.count(a_)==1; HEAD,MAIN=src.split(a_); exec(compile(HEAD,'edit5.py','exec'),globals())
import inspect
MGN=[]
def patch_sim():
    src=inspect.getsource(sim); a="bad|=(((X[:,:,2]-ref[:,1:KN+1,2]).abs()>.25)|((q2m(X[:,:,3:7])[...,2,:]*q2m(ref[:,1:KN+1,3:7])[...,2,:]).sum(-1)<np.cos(1.))).any(1)"
    assert src.count(a)==1; src=src.replace(a,a+"; MGN.append(torch.maximum((X[:,:,2]-ref[:,1:KN+1,2]).abs()/.25,(q2m(X[:,:,3:7])[...,2,:]*q2m(ref[:,1:KN+1,3:7])[...,2,:]).sum(-1).clamp(-1,1).acos()).amax(1))"); M_=sys.modules[sim.__module__] if sim.__module__ in sys.modules and hasattr(sys.modules[sim.__module__],'sim') else None
    gb=inspect.unwrap(sim).__globals__; gb['MGN']=MGN; exec(compile(src,'sim7','exec'),gb); return gb['sim']
sim0=sim; sim7=patch_sim(); globals()['sim']=sim7; inspect.unwrap(Editor.sims).__globals__['sim']=sim7
REP=[]
def patch_judge():
    jg=inspect.unwrap(judge).__globals__; f0=jg['replay']; src=inspect.getsource(f0); a="    f=lambda x:x.view(m,R).mean(1).cpu().numpy()"; assert src.count(a)==1
    gb=inspect.unwrap(f0).__globals__; gb['REP']=REP; exec(compile(src.replace(a,"    REP.append((100*gl/c).view(m,R).cpu().numpy()); "+a.strip()),'replay7','exec'),gb); jg['replay']=gb['replay']
patch_judge(); judge0=judge
def judge(Q,nms,*a,**k):
    O=judge0(Q,nms,*a,**k); r=REP[-1].reshape(len(nms),len(Q),-1)
    for i,x in enumerate(nms): O[x]['rep']=[[round(float(v),2) for v in y] for y in r[i]]; O[x]['spr']=(r[i].max(1)-r[i].min(1)).tolist()
    return O
def sims7(s,*a,**k):
    MGN.clear(); R=_sims(s,*a,**k); g=torch.stack(MGN,1); W=s.W; j=(torch.arange(g.shape[1],device=D)//2).clamp(max=W-1); R['mg']=1-torch.stack([g[:,j==w].amax(1) for w in range(W)],1); return R
_sims=Editor.sims; Editor.sims=sims7
def edit6(s,it,L,M,P,verbose=True,U0=None,M0=None,seed=100):
    a=len(P); m,W,G=s.m,s.W,s.G; am=a*m; col=lambda k,d:torch.tensor([float(p.get(k,d)) for p in P],device=D).repeat_interleave(m); lam=torch.tensor([[float(v) for v in str(p.get('lam',.003)).split('/')] for p in P],device=D).repeat_interleave(m,0); assert lam.shape[1]==L; seed=int(os.environ.get('SEED') or seed)
    wl,wg,r,upd,irl,mb,dn,mn,up_,rf,kp,uu,cf,js,ms,mk,sm,bt,kq,fs,po,da=[col(k,d) for k,d in (('wl',1),('wg',3),('r',.5),('upd',3),('irl',1),('mb',1),('dn',1),('mn',.01),('up',4),('rf',0),('kp',0),('uu',0),('cf',0),('js',0),('ms',0),('mk',1),('sm',.15),('bt',0),('kq',0),('fs',0),('po',2),('da',0))]; g_=lambda k,d:int(P[0].get(k,d)); chk,nb=g_('chk',0),g_('nb',4); assert all(int(p.get('chk',0))==chk for p in P); ch_=g_('ca',0); cw=torch.ones(am,35,device=D); one=torch.ones(am,G,device=D)
    s.clip=clip=torch.arange(m,device=D).repeat(a); s.kcount=len(range(0,s.T-1,KN)); hh=s.h[clip]; ar=torch.arange(am,device=D)
    def scr(R,n):
        rp=lambda v:v.repeat_interleave(n)[:,None]; bar=((1-R['mg']/rp(ms).clamp(min=1e-9)).clamp(0,1).square().sum(1)*(rp(bt)*(rp(ms)>0))[:,0]); w=s.wsc(R)+bar; return w.view(am,n),(w-500*R['bad']*(1-fs.repeat_interleave(n))).view(am,n),R['mg'].view(am,n,W).mean(1)
    NV=[]
    def noise():
        k=max(1e-9,1); d=torch.stack([z[2] for z in NV]).sum(0).clamp(min=1e-9)[:,None]; sm=lambda v:torch.nn.functional.avg_pool1d(torch.nn.functional.pad(v[:,None],(1,1),mode='replicate'),3,1)[:,0]; return sm(torch.stack([z[0] for z in NV]).sum(0)/d),sm(torch.stack([z[1] for z in NV]).sum(0)/d)
    def look(R):
        n=R['glob'].shape[0]//am; e,o,c=s.lin(R,(ar*n)[:,None].expand(-1,W),n,hh); bw=c['bw']; w_=(1-bw*mb[:,None,None]).clamp(min=1e-3); c['bw']=bw.mean(1); av=lambda x:(x*w_[...,None]).sum(1)/w_.sum(1)[...,None]; ea,oa=av(e),av(o); NV.append((((e-ea[:,None])*w_[...,None].sqrt()).square().sum((1,3)),((o-oa[:,None])*w_[...,None].sqrt()).square().sum((1,3)),torch.full((am,),n-1.,device=D))); return ea,oa,c,w_.sum(1)
    def hist(R,V,n): return (R['U'].view(am,n,G,35),s.allerr(R,hh,am),1-R['badw'].view(am,n,W),R['Fb'].view(am,n,G,3))
    M0=M0 or int(os.environ.get('M0') or M); U=torch.zeros(am,G,35,device=D) if U0 is None else U0.clone(); R=s.sims(clip.repeat_interleave(M0),U.repeat_interleave(M0,0),seed); w0,w1,m0=scr(R,M0); H=[hist(R,U,M0)]
    S=[dict(U=U,n=torch.full((am,),float(M0),device=D),s=w0.mean(1),sn=w1.mean(1),mg=m0,v=(w1-w1.mean(1,keepdim=True)).square().sum(1),f=R['bad'].view(am,M0).mean(1),L=look(R),live=torch.ones(am,dtype=torch.bool,device=D))]
    SH=[]; SK=[]; mu=torch.ones(am,device=D); inc=torch.zeros(am,dtype=torch.long,device=D); fail=torch.zeros(am,dtype=torch.bool,device=D); tr=[R['glob'].view(a,m,M0).mean(2).log().mean(1).exp().tolist()]; info=[]
    pick=lambda k,ix:torch.stack([x[k] for x in S],1)[ar[ix],inc[ix]]
    def crit():
        n=torch.stack([x['n'] for x in S],1); sc=torch.stack([x['s'] for x in S],1); lv=torch.stack([x['live'] for x in S],1); v=torch.stack([x['v'] for x in S],1); df=(n-1).clamp(min=0); p2=((v*lv).sum(1)/(df*lv).sum(1).clamp(min=1))[:,None]; po_=po[:,None]; sd=((v+po_*p2)/(df+po_)).sqrt(); return torch.where(lv,sc+kq[:,None]*sd+kp[:,None]*sd/n.clamp(min=1).sqrt(),torch.full_like(sc,9e8)),n
    for i in range(it):
        mj=torch.stack([z['mg'] for z in S],1)[ar,inc]; kn_=torch.arange(G,device=D)//2; mp=torch.nn.functional.pad(mj,(1,1),mode='replicate'); mw_=torch.minimum(torch.minimum(mp[:,:-2],mp[:,1:-1]),mp[:,2:])[:,kn_.clamp(max=W-1)]; on=((ms>0)&(mk>0))[:,None]; sk=torch.where(on,torch.minimum(torch.maximum(mw_/ms[:,None].clamp(min=1e-9),sm[:,None]),torch.ones_like(mw_)),torch.ones_like(mw_)); SK.append(float(sk.mean()))
        ve,vo=noise(); _,n_=crit(); ni=n_[ar,inc]; ref=(fail&(ni<rf))|(i>=it-cf); X=[]; t=sync()
        for x in range(0,am,10):
            ix=ar[x:x+10]; k=len(ix); gt=lambda f:torch.stack([f(z)[ix] for z in S],1)[torch.arange(k,device=D),inc[ix]]; cc={q:gt(lambda z:z['L'][2][q]) for q in S[0]['L'][2]}; ef,of=gt(lambda z:z['L'][0]),gt(lambda z:z['L'][1]); A=s.response(cc,clip[ix])
            if float(upd[ix].max())>0:
                xh,eh,hw,fh=[torch.cat([u[j][ix] for u in H],1) for j in range(4)]; hw=hw.transpose(1,2)[...,None]; N=xh.shape[1]; rp=lambda v:v.repeat_interleave(N,0); f=s.feats(((xh-cc['Um'][:,None])/SC_).flatten(0,1),rp(hh[ix])).view(k,N,W,280).transpose(1,2)*hw; fe=s.endo((fh-cc['Fm'][:,None]).flatten(0,1),rp(hh[ix])).view(k,N,W,280).transpose(1,2)*hw; f=f-fe
                de=(eh-ef[:,None]).transpose(1,2)*hw-fe@A; up=upd[ix][:,None,None,None]; A=A+(up>0).float()*(f.transpose(2,3)@torch.linalg.solve(f@f.transpose(2,3)+torch.where(up>0,up,torch.ones_like(up))*torch.eye(N,device=D),de-f@A)); del f,de,fe
            if float(js[ix].max())>0: nk=ni[ix][:,None]; fj=lambda v,z:(1-js[ix][:,None]*v[ix]/(nk*z.square().sum(2)).clamp(min=1e-9)).clamp(min=0)[...,None]; ef,of=ef*fj(ve,ef),of*fj(vo,of); SH.append((float(fj(ve,ef).mean()),float(fj(vo,of).mean())))
            s.L.build(A,hh[ix],cc['sat']); rl,rg=s.L.robust(ef,of,irl[ix]); gd=(1-mb[ix][:,None]*(cc['bw']>.99).float())[:,:,None]; HH,gg=s.L.normal(ef,of,wl[ix][:,None,None]*rl*gd,wg[ix][:,None,None]*rg*gd); y=s.L.solve(HH,gg,(lam[ix]*mu[ix,None])[:,:,None]/sk[ix].square()[:,None],cw[ix]); rr=r[ix][:,None,None,None]*sk[ix][:,None,:,None]; sh=y.square().mean(3,keepdim=True).sqrt(); y=y*torch.where(rr>0,rr/torch.maximum(sh,rr.clamp(min=1e-9)),torch.ones_like(sh)); X.append(y)
        s.t['solve']+=sync()-t; X=torch.cat(X); U=torch.stack([z['U'] for z in S],1)[ar,inc]; VL=U[:,None]+X*SC_*(~ref)[:,None,None,None]; RL=s.sims(clip.repeat_interleave(L*M),VL.flatten(0,1).repeat_interleave(M,0),seed+1+i)
        for l in range(L):
          V=VL[:,l]; ix=(ar[:,None]*L*M+l*M+torch.arange(M,device=D)).flatten(); R={k:(v[ix] if torch.is_tensor(v) and v.shape[:1]==(am*L*M,) else v) for k,v in RL.items()}; w0,w1,m0=scr(R,M); f0=R['bad'].view(am,M).mean(1); lk=look(R); H.append(hist(R,V,M)); mean=w0.mean(1); mn1=w1.mean(1); var=(w1-mn1[:,None]).square().sum(1)
          # refreshed motions: pool with the current command
          for q in range(len(S)):
              z=S[q]; h=ref&(inc==q)
              if not bool(h.any()): continue
              n=z['n']; nn=n+M; d=mean-z['s']; d1=mn1-z['sn']; g=lambda x,y:torch.where(h.view(-1,*[1]*(x.dim()-1)),y,x); z['v']=g(z['v'],z['v']+var+d1.square()*n*M/nn); z['sn']=g(z['sn'],z['sn']+d1*M/nn); z['mg']=g(z['mg'],z['mg']+(m0-z['mg'])*(M/nn)[:,None]); z['s']=g(z['s'],z['s']+d*M/nn); z['f']=g(z['f'],(z['f']*n+f0*M)/nn); e,o,c,w=z['L']; w2=lk[3]; b=(w2/(w+w2))[...,None]; b1=M/nn; bb=b[...,0].mean(1); z['L']=(g(e,e+(lk[0]-e)*b),g(o,o+(lk[1]-o)*b),{k:g(v,v+(lk[2][k]-v)*(bb if k in ('Um','Fm') else b1).view(-1,*[1]*(v.dim()-1))) for k,v in c.items()},g(w,w+w2)); z['n']=g(n,nn)
          S.append(dict(U=V,n=torch.full((am,),float(M),device=D),s=mean,sn=mn1,mg=m0,v=var,f=f0,L=lk,live=~ref))
        cr,n_=crit(); new=cr.argmin(1); acc=~ref&(new>=len(S)-L); bad=~ref&~acc; mu=torch.where(acc,mu*torch.where(it-1-i>=da,dn,torch.ones_like(dn)),torch.where(bad&(n_[ar,inc]>=uu*M),mu*up_,mu)).clamp(max=1e4); mu=torch.maximum(mu,mn); fail=bad; inc=new
        info.append((RL['glob'].view(a,m,L*M).mean(2).log().mean(1).exp().tolist(),RL['bad'].view(a,m,L*M).mean(2).mean(1).tolist(),[[int(v.view(a,-1)[q].sum()) for v in (acc,bad,ref)] for q in range(a)]))
    if verbose:
        for q in range(a): print('  ',P[q],round(tr[0][q],1),' '.join(f'{x[0][q]:.1f}({100*x[1][q]:.0f}){x[2][q]}' for x in info),flush=True)
    if verbose and SH: q_=np.array(SH); print('   mean shrinkage (local, offset) by round',np.round(q_.reshape(it,-1,2).mean(1),2).tolist(),flush=True)
    if verbose and float(ms.max())>0: print('   mean step limit by round',np.round(np.array(SK),2).tolist(),flush=True)
    cr,n_=crit(); UB=torch.stack([z['U'] for z in S],1)[ar,inc].clone(); F=torch.stack([z['f'] for z in S],1)
    if chk:
        risk=(F[ar,inc]>0)|(F[:,-L:]>0).any(1); ri=torch.arange(am,device=D) if ch_ else torch.nonzero(risk)[:,0]
        if len(ri):
            c2=cr.clone(); c2[:,0]=9e9; assert len(S)>nb; t3=torch.cat((torch.zeros(len(ri),1,dtype=torch.long,device=D),c2.topk(nb,1,largest=False).indices[ri]),1); C=torch.stack([z['U'][ri] for z in S],1)[torch.arange(len(ri),device=D)[:,None],t3]; k,nc=len(ri),nb+1; R=s.sims(clip[ri].repeat_interleave(nc*chk),C.repeat_interleave(chk,1).flatten(0,1),seed+77); y=(s.wsc(R)).view(k,nc,chk).mean(2); f_=R['bad'].view(k,nc,chk).mean(2); sc=torch.stack([z['s'] for z in S],1)[ri[:,None],t3]; nn=n_[ri[:,None],t3]*(cr[ri[:,None],t3]<9e7); y=(y*chk+sc*nn)/(chk+nn); j=y.argmin(1); q_=torch.arange(k,device=D); UB[ri]=C[q_,j]
            if verbose: print('   checked',k,'choice (unedited, best, 2nd, ..)',torch.bincount(j,minlength=nc).tolist(),'fall rate',round(float(f_[q_,j].mean()),3),flush=True)
    return U.view(a,m,G,35),UB.view(a,m,G,35)
Editor.edit=edit6
if __name__=='__main__': exec(compile('if True:'+MAIN,'edit5.py main','exec'),globals())
