"""edit6.py -> edit7.py by text replacement. Fixes two errors of edit6 (variance counted twice after a refresh; the fall penalty inside the pooled sd) and adds the margin to the fall limits.
new options:
ms   safe margin (0 = off). margin of a window = 1 - max over its steps of max(|height error|/25 cm, angle of gravity/1 rad), mean over the replays of the command
mk   1: steps are limited where the margin is small: s_k = clip(m_k/ms, sm, 1), m_k = least margin of the windows around knot k; damping of the knot / s_k^2, step limit * s_k
sm   floor of s_k (.15)
bt   the score of a replay gets bt * sum over windows of clip(1 - m/ms, 0, 1)^2 (cm)
kq   commands are compared by mean + kq*sd_c + kp*sd_c/sqrt(n); sd_c^2 = (own sum of squares + 2*pooled variance)/(own degrees of freedom + 2), all without the fall penalty
fs   1: the spread is that of the full score, fall penalty included (a motion on which commands fall has uncertain scores)
po   prior degrees of freedom of the pooled variance in sd_c (2); 1e6 = pooled over all commands of the motion
da   the damping falls after a success (factor dn) only while more than da rounds are left; in the last da rounds it can only rise"""
t=open('edit6.py').read()
def rep(a,b,n=1):
    global t
    assert t.count(a)==n,(a,t.count(a)); t=t.replace(a,b)
rep('"""edit5 with pooled','"""edit7: edit6 with margins to a fall, see mk7.py. edit5 with pooled')
# simulator: margin per 10 steps
rep("def edit6(s,it","""import inspect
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
def edit6(s,it""")
rep("rf,kp,uu,cf,js=[col(k,d)","rf,kp,uu,cf,js,ms,mk,sm,bt,kq,fs,po,da=[col(k,d)"); rep("('cf',0),('js',0))","('cf',0),('js',0),('ms',0),('mk',1),('sm',.15),('bt',0),('kq',0),('fs',0),('po',2),('da',0))")
# score with barrier (wb) and its part without the fall penalty (wn)
rep("    NV=[]\n","""    def scr(R,n):
        rp=lambda v:v.repeat_interleave(n)[:,None]; bar=((1-R['mg']/rp(ms).clamp(min=1e-9)).clamp(0,1).square().sum(1)*(rp(bt)*(rp(ms)>0))[:,0]); w=s.wsc(R)+bar; return w.view(am,n),(w-500*R['bad']*(1-fs.repeat_interleave(n))).view(am,n),R['mg'].view(am,n,W).mean(1)
    NV=[]\n""")
rep("w0=s.wsc(R).view(am,M0); H=[hist(R,U,M0)]","w0,w1,m0=scr(R,M0); H=[hist(R,U,M0)]")
rep("v=(w0-w0.mean(1,keepdim=True)).square().sum(1)","sn=w1.mean(1),mg=m0,v=(w1-w1.mean(1,keepdim=True)).square().sum(1)")
rep("sd=(v.sum(1)/((n-1).clamp(min=0)*lv).sum(1).clamp(min=1)).sqrt(); return torch.where(lv,sc+(kp*sd)[:,None]/n.clamp(min=1).sqrt(),torch.full_like(sc,9e8)),n","df=(n-1).clamp(min=0); p2=((v*lv).sum(1)/(df*lv).sum(1).clamp(min=1))[:,None]; po_=po[:,None]; sd=((v+po_*p2)/(df+po_)).sqrt(); return torch.where(lv,sc+kq[:,None]*sd+kp[:,None]*sd/n.clamp(min=1).sqrt(),torch.full_like(sc,9e8)),n")
# limits on the step
rep("        ve,vo=noise(); _,n_=crit();","""        mj=torch.stack([z['mg'] for z in S],1)[ar,inc]; kn_=torch.arange(G,device=D)//2; mp=torch.nn.functional.pad(mj,(1,1),mode='replicate'); mw_=torch.minimum(torch.minimum(mp[:,:-2],mp[:,1:-1]),mp[:,2:])[:,kn_.clamp(max=W-1)]; on=((ms>0)&(mk>0))[:,None]; sk=torch.where(on,torch.minimum(torch.maximum(mw_/ms[:,None].clamp(min=1e-9),sm[:,None]),torch.ones_like(mw_)),torch.ones_like(mw_)); SK.append(float(sk.mean()))
        ve,vo=noise(); _,n_=crit();""")
rep("*one[ix][:,None],cw[ix]); rr=r[ix][:,None,None,None];","/sk[ix].square()[:,None],cw[ix]); rr=r[ix][:,None,None,None]*sk[ix][:,None,:,None];")
rep("    SH=[]; mu=","    SH=[]; SK=[]; mu=")
rep("torch.where(acc,mu*dn,","torch.where(acc,mu*torch.where(it-1-i>=da,dn,torch.ones_like(dn)),")
rep("w0=s.wsc(R).view(am,M); f0=","w0,w1,m0=scr(R,M); f0=")
rep("mean=w0.mean(1); var=(w0-mean[:,None]).square().sum(1)","mean=w0.mean(1); mn1=w1.mean(1); var=(w1-mn1[:,None]).square().sum(1)")
rep("d=mean-z['s']; g=","d=mean-z['s']; d1=mn1-z['sn']; g=")
rep("z['v']+var+d.square()*n*M/nn)","z['v']+var+d1.square()*n*M/nn); z['sn']=g(z['sn'],z['sn']+d1*M/nn); z['mg']=g(z['mg'],z['mg']+(m0-z['mg'])*(M/nn)[:,None])")
rep("s=mean,v=var,","s=mean,sn=mn1,mg=m0,v=var,")
# regression inputs are pooled with the same weights as the errors
rep("b1=M/nn; z['L']=(","b1=M/nn; bb=b[...,0].mean(1); z['L']=(")
rep("{k:g(v,v+(lk[2][k]-v)*b1.view(-1,*[1]*(v.dim()-1))) for k,v in c.items()}","{k:g(v,v+(lk[2][k]-v)*(bb if k in ('Um','Fm') else b1).view(-1,*[1]*(v.dim()-1))) for k,v in c.items()}")
rep("    cr,n_=crit(); UB=","    if verbose and float(ms.max())>0: print('   mean step limit by round',np.round(np.array(SK),2).tolist(),flush=True)\n    cr,n_=crit(); UB=")
# exact budget and no silent defaults: the final check only with one setting per run
rep("chk,nb=g_('chk',8),g_('nb',4)","chk,nb=g_('chk',0),g_('nb',4); assert all(int(p.get('chk',0))==chk for p in P)")
rep("max(2,M))","M)")
rep("y=s.wsc(R).view(k,nc,chk).mean(2)","y=(s.wsc(R)).view(k,nc,chk).mean(2)")
rep("c2=cr.clone(); c2[:,0]=9e9;","c2=cr.clone(); c2[:,0]=9e9; assert len(S)>nb;")
open('edit7.py','w').write(t); print('ok',len(t))
# ---- several dampings per round: every candidate is an entry of its own, all replays of a refresh belong to the current command
t=open('edit7.py').read()
rep("assert L==1; a=len(P)","a=len(P)"); rep("lam=col('lam',.003);","lam=torch.tensor([[float(v) for v in str(p.get('lam',.003)).split('/')] for p in P],device=D).repeat_interleave(m,0); assert lam.shape[1]==L;")
rep("(lam[ix]*mu[ix])[:,None,None]/sk[ix].square()[:,None]","(lam[ix]*mu[ix,None])[:,:,None]/sk[ix].square()[:,None]"); rep("X.append(y[:,0])","X.append(y)")
rep("V=U+X*SC_*(~ref)[:,None,None]; R=s.sims(clip.repeat_interleave(M),V.repeat_interleave(M,0),seed+1+i); ","VL=U[:,None]+X*SC_*(~ref)[:,None,None,None]; RL=s.sims(clip.repeat_interleave(L*M),VL.flatten(0,1).repeat_interleave(M,0),seed+1+i)\n        for l in range(L):\n          V=VL[:,l]; ix=(ar[:,None]*L*M+l*M+torch.arange(M,device=D)).flatten(); R={k:(v[ix] if torch.is_tensor(v) and v.shape[:1]==(am*L*M,) else v) for k,v in RL.items()}; ")
i=t.index("        # refreshed motions: pool"); j=t.index("cr,n_=crit(); new=cr.argmin(1)"); blk=t[i:j]; t=t[:i]+'\n'.join(('  '+x if x.strip() else x) for x in blk.split('\n'))+"\n        "+t[j:]
rep("live=~ref)); \n","live=~ref))\n") if "live=~ref)); \n" in t else None
rep("new==len(S)-1","new>=len(S)-L")
rep("info.append((R['glob'].view(a,m,M).mean(2).log().mean(1).exp().tolist(),f0.view(a,m).mean(1).tolist()","info.append((RL['glob'].view(a,m,L*M).mean(2).log().mean(1).exp().tolist(),RL['bad'].view(a,m,L*M).mean(2).mean(1).tolist()")
rep("(F[:,-1]>0)","(F[:,-L:]>0).any(1)")
open('edit7.py','w').write(t); print('ok',len(t))