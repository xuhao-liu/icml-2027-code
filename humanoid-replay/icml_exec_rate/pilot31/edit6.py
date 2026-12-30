"""edit5 with pooled statistics per command (one candidate per round, whole replays only).
rf   a failed round is followed by M more replays of the current command, as long as it has fewer than rf replays (0 = never)
kp   commands are compared by mean score + kp * sd / sqrt(number of replays), sd = pooled sd of the motion between replays of one command
cf   the last cf rounds replay the current command only (whichever is current after every one of them)
js   positive-part James-Stein factor on the errors of every window, 1-js*v/(n|e|^2), v = variance between replays of one command (pooled over all commands so far and three windows)
uu   1: damping is raised only by a failure of a step from a command with at least uu*M replays
rest as in edit5 (lam, up, dn, mn, r, upd, irl, wl, wg, mb, chk, nb)"""
import sys; src=open('/data/private/user8/opensource/icml_exec_rate/pilot31/edit5.py').read(); a_="if __name__=='__main__':"; assert src.count(a_)==1; HEAD,MAIN=src.split(a_); exec(compile(HEAD,'edit5.py','exec'),globals())
def edit6(s,it,L,M,P,verbose=True,U0=None,M0=None,seed=100):
    assert L==1; a=len(P); m,W,G=s.m,s.W,s.G; am=a*m; col=lambda k,d:torch.tensor([float(p.get(k,d)) for p in P],device=D).repeat_interleave(m); lam=col('lam',.003); seed=int(os.environ.get('SEED') or seed)
    wl,wg,r,upd,irl,mb,dn,mn,up_,rf,kp,uu,cf,js=[col(k,d) for k,d in (('wl',1),('wg',3),('r',.5),('upd',3),('irl',1),('mb',1),('dn',1),('mn',.01),('up',4),('rf',0),('kp',0),('uu',0),('cf',0),('js',0))]; g_=lambda k,d:int(P[0].get(k,d)); chk,nb=g_('chk',8),g_('nb',4); ch_=g_('ca',0); cw=torch.ones(am,35,device=D); one=torch.ones(am,G,device=D)
    s.clip=clip=torch.arange(m,device=D).repeat(a); s.kcount=len(range(0,s.T-1,KN)); hh=s.h[clip]; ar=torch.arange(am,device=D)
    NV=[]
    def noise():
        k=max(1e-9,1); d=torch.stack([z[2] for z in NV]).sum(0).clamp(min=1e-9)[:,None]; sm=lambda v:torch.nn.functional.avg_pool1d(torch.nn.functional.pad(v[:,None],(1,1),mode='replicate'),3,1)[:,0]; return sm(torch.stack([z[0] for z in NV]).sum(0)/d),sm(torch.stack([z[1] for z in NV]).sum(0)/d)
    def look(R):
        n=R['glob'].shape[0]//am; e,o,c=s.lin(R,(ar*n)[:,None].expand(-1,W),n,hh); bw=c['bw']; w_=(1-bw*mb[:,None,None]).clamp(min=1e-3); c['bw']=bw.mean(1); av=lambda x:(x*w_[...,None]).sum(1)/w_.sum(1)[...,None]; ea,oa=av(e),av(o); NV.append((((e-ea[:,None])*w_[...,None].sqrt()).square().sum((1,3)),((o-oa[:,None])*w_[...,None].sqrt()).square().sum((1,3)),torch.full((am,),n-1.,device=D))); return ea,oa,c,w_.sum(1)
    def hist(R,V,n): return (R['U'].view(am,n,G,35),s.allerr(R,hh,am),1-R['badw'].view(am,n,W),R['Fb'].view(am,n,G,3))
    M0=M0 or int(os.environ.get('M0') or max(2,M)); U=torch.zeros(am,G,35,device=D) if U0 is None else U0.clone(); R=s.sims(clip.repeat_interleave(M0),U.repeat_interleave(M0,0),seed); w0=s.wsc(R).view(am,M0); H=[hist(R,U,M0)]
    S=[dict(U=U,n=torch.full((am,),float(M0),device=D),s=w0.mean(1),v=(w0-w0.mean(1,keepdim=True)).square().sum(1),f=R['bad'].view(am,M0).mean(1),L=look(R),live=torch.ones(am,dtype=torch.bool,device=D))]
    SH=[]; mu=torch.ones(am,device=D); inc=torch.zeros(am,dtype=torch.long,device=D); fail=torch.zeros(am,dtype=torch.bool,device=D); tr=[R['glob'].view(a,m,M0).mean(2).log().mean(1).exp().tolist()]; info=[]
    pick=lambda k,ix:torch.stack([x[k] for x in S],1)[ar[ix],inc[ix]]
    def crit():
        n=torch.stack([x['n'] for x in S],1); sc=torch.stack([x['s'] for x in S],1); lv=torch.stack([x['live'] for x in S],1); v=torch.stack([x['v'] for x in S],1); sd=(v.sum(1)/((n-1).clamp(min=0)*lv).sum(1).clamp(min=1)).sqrt(); return torch.where(lv,sc+(kp*sd)[:,None]/n.clamp(min=1).sqrt(),torch.full_like(sc,9e8)),n
    for i in range(it):
        ve,vo=noise(); _,n_=crit(); ni=n_[ar,inc]; ref=(fail&(ni<rf))|(i>=it-cf); X=[]; t=sync()
        for x in range(0,am,10):
            ix=ar[x:x+10]; k=len(ix); gt=lambda f:torch.stack([f(z)[ix] for z in S],1)[torch.arange(k,device=D),inc[ix]]; cc={q:gt(lambda z:z['L'][2][q]) for q in S[0]['L'][2]}; ef,of=gt(lambda z:z['L'][0]),gt(lambda z:z['L'][1]); A=s.response(cc,clip[ix])
            if float(upd[ix].max())>0:
                xh,eh,hw,fh=[torch.cat([u[j][ix] for u in H],1) for j in range(4)]; hw=hw.transpose(1,2)[...,None]; N=xh.shape[1]; rp=lambda v:v.repeat_interleave(N,0); f=s.feats(((xh-cc['Um'][:,None])/SC_).flatten(0,1),rp(hh[ix])).view(k,N,W,280).transpose(1,2)*hw; fe=s.endo((fh-cc['Fm'][:,None]).flatten(0,1),rp(hh[ix])).view(k,N,W,280).transpose(1,2)*hw; f=f-fe
                de=(eh-ef[:,None]).transpose(1,2)*hw-fe@A; up=upd[ix][:,None,None,None]; A=A+(up>0).float()*(f.transpose(2,3)@torch.linalg.solve(f@f.transpose(2,3)+torch.where(up>0,up,torch.ones_like(up))*torch.eye(N,device=D),de-f@A)); del f,de,fe
            if float(js[ix].max())>0: nk=ni[ix][:,None]; fj=lambda v,z:(1-js[ix][:,None]*v[ix]/(nk*z.square().sum(2)).clamp(min=1e-9)).clamp(min=0)[...,None]; ef,of=ef*fj(ve,ef),of*fj(vo,of); SH.append((float(fj(ve,ef).mean()),float(fj(vo,of).mean())))
            s.L.build(A,hh[ix],cc['sat']); rl,rg=s.L.robust(ef,of,irl[ix]); gd=(1-mb[ix][:,None]*(cc['bw']>.99).float())[:,:,None]; HH,gg=s.L.normal(ef,of,wl[ix][:,None,None]*rl*gd,wg[ix][:,None,None]*rg*gd); y=s.L.solve(HH,gg,(lam[ix]*mu[ix])[:,None,None]*one[ix][:,None],cw[ix]); rr=r[ix][:,None,None,None]; sh=y.square().mean(3,keepdim=True).sqrt(); y=y*torch.where(rr>0,rr/torch.maximum(sh,rr.clamp(min=1e-9)),torch.ones_like(sh)); X.append(y[:,0])
        s.t['solve']+=sync()-t; X=torch.cat(X); U=torch.stack([z['U'] for z in S],1)[ar,inc]; V=U+X*SC_*(~ref)[:,None,None]; R=s.sims(clip.repeat_interleave(M),V.repeat_interleave(M,0),seed+1+i); w0=s.wsc(R).view(am,M); f0=R['bad'].view(am,M).mean(1); lk=look(R); H.append(hist(R,V,M)); mean=w0.mean(1); var=(w0-mean[:,None]).square().sum(1)
        # refreshed motions: pool with the current command
        for q in range(len(S)):
            z=S[q]; h=ref&(inc==q)
            if not bool(h.any()): continue
            n=z['n']; nn=n+M; d=mean-z['s']; g=lambda x,y:torch.where(h.view(-1,*[1]*(x.dim()-1)),y,x); z['v']=g(z['v'],z['v']+var+d.square()*n*M/nn); z['s']=g(z['s'],z['s']+d*M/nn); z['f']=g(z['f'],(z['f']*n+f0*M)/nn); e,o,c,w=z['L']; w2=lk[3]; b=(w2/(w+w2))[...,None]; b1=M/nn; z['L']=(g(e,e+(lk[0]-e)*b),g(o,o+(lk[1]-o)*b),{k:g(v,v+(lk[2][k]-v)*b1.view(-1,*[1]*(v.dim()-1))) for k,v in c.items()},g(w,w+w2)); z['n']=g(n,nn)
        S.append(dict(U=V,n=torch.full((am,),float(M),device=D),s=mean,v=var,f=f0,L=lk,live=~ref)); cr,n_=crit(); new=cr.argmin(1); acc=~ref&(new==len(S)-1); bad=~ref&~acc; mu=torch.where(acc,mu*dn,torch.where(bad&(n_[ar,inc]>=uu*M),mu*up_,mu)).clamp(max=1e4); mu=torch.maximum(mu,mn); fail=bad; inc=new
        info.append((R['glob'].view(a,m,M).mean(2).log().mean(1).exp().tolist(),f0.view(a,m).mean(1).tolist(),[[int(v.view(a,-1)[q].sum()) for v in (acc,bad,ref)] for q in range(a)]))
    if verbose:
        for q in range(a): print('  ',P[q],round(tr[0][q],1),' '.join(f'{x[0][q]:.1f}({100*x[1][q]:.0f}){x[2][q]}' for x in info),flush=True)
    if verbose and SH: q_=np.array(SH); print('   mean shrinkage (local, offset) by round',np.round(q_.reshape(it,-1,2).mean(1),2).tolist(),flush=True)
    cr,n_=crit(); UB=torch.stack([z['U'] for z in S],1)[ar,inc].clone(); F=torch.stack([z['f'] for z in S],1)
    if chk:
        risk=(F[ar,inc]>0)|(F[:,-1]>0); ri=torch.arange(am,device=D) if ch_ else torch.nonzero(risk)[:,0]
        if len(ri):
            c2=cr.clone(); c2[:,0]=9e9; t3=torch.cat((torch.zeros(len(ri),1,dtype=torch.long,device=D),c2.topk(nb,1,largest=False).indices[ri]),1); C=torch.stack([z['U'][ri] for z in S],1)[torch.arange(len(ri),device=D)[:,None],t3]; k,nc=len(ri),nb+1; R=s.sims(clip[ri].repeat_interleave(nc*chk),C.repeat_interleave(chk,1).flatten(0,1),seed+77); y=s.wsc(R).view(k,nc,chk).mean(2); f_=R['bad'].view(k,nc,chk).mean(2); sc=torch.stack([z['s'] for z in S],1)[ri[:,None],t3]; nn=n_[ri[:,None],t3]*(cr[ri[:,None],t3]<9e7); y=(y*chk+sc*nn)/(chk+nn); j=y.argmin(1); q_=torch.arange(k,device=D); UB[ri]=C[q_,j]
            if verbose: print('   checked',k,'choice (unedited, best, 2nd, ..)',torch.bincount(j,minlength=nc).tolist(),'fall rate',round(float(f_[q_,j].mean()),3),flush=True)
    return U.view(a,m,G,35),UB.view(a,m,G,35)
Editor.edit=edit6
if __name__=='__main__': exec(compile('if True:'+MAIN,'edit5.py main','exec'),globals())
