"""response data from branches that share one state. Base replays (8 s, run-time feedback as in use) of commands that the editor itself produces (0, 1, 2 joint steps) or random edits.
For every window: N runs of 60 steps from the state of the base replay one window earlier, command = the one executed there + dither of the eight knots around the window, no feedback inside the branch.
stored per window: context (reference, state, executed edits), error vector of the base, dithers relative to the knot at the window start, start-reset error changes. usage: gen3.py outdir seed batches resp   env TRK, SRCS, GB (motions per batch)"""
import sys; A=sys.argv; sys.argv=['x']; from core4 import *; sys.argv=A
out,seed,nb=A[1],int(A[2]),int(A[3]); resp=A[4]; B,N,T=int(os.environ.get('GB','128')),int(os.environ.get('NB','16')),400; rg=np.random.default_rng(1000+seed); L0='/home/user8/borderline_run_storage/'; os.makedirs(out,exist_ok=True)
tilt=lambda x:np.abs(2*(x[:,3]*x[:,5]-x[:,4]*x[:,6])).max()<np.sin(np.pi/3)
SR=[(k,float(v)) for k,v in (x.split(':') for x in os.environ.get('SRCS','A:.4,H:.3,L:.3').split(','))]; Z={}
for k,_ in SR:
    z=np.load(L0+dict(A='rejoin_learn_20261222/train.npz',H='rejoin_learn_20261222/ht640.npz',L='lafan_g1_20261227/lafA.npz')[k]); n=z['n']; ids=np.load('../pilot27/train_idx.npy') if k=='H' else np.arange(len(n)); ids=ids[n[ids]>=T+5]
    if k=='L': # the first 40 clips of the fixed shuffle stay out: they are used for tuning
        q,s0=z['q'],np.cumsum(n)-n; o_=np.array([i for i in np.flatnonzero(n>=1505) if tilt(q[s0[i]:s0[i]+1500])]); np.random.default_rng(11).shuffle(o_); print('kept for tuning',o_[:40].tolist()); ids=np.setdiff1d(ids,o_[:40])
    Z[k]=(z['q'],n,np.cumsum(n)-n,ids,n[ids]/n[ids].sum()); print(k,'clips',len(ids),'minutes',round(n[ids].sum()/3000,1),flush=True)
def piece():
    while True:
        k=rg.choice(len(SR),p=np.array([v for _,v in SR])/sum(v for _,v in SR)); q,n,s,ids,p=Z[SR[k][0]]; i=rg.choice(ids,p=p); o=int(rg.integers(0,n[i]-T-1)); x=q[s[i]+o:s[i]+o+T]
        if tilt(x): return x.astype('f').copy(),k,int(i)
FBK=int(os.environ.get('FBK','0')); BLK=16384 if HG else 6144; buf=[]; tot=0; t0_=time.time(); E=None; m_=BLK//N; on=TTC(m_*N); clip=torch.arange(B,device=D)
for b in range(nb):
    P=[piece() for _ in range(B)]; Q=torch.tensor(np.stack([p[0] for p in P])).to(D); Q[...,:2]-=Q[:,:1,:2].clone(); Q=ema(Q) if HG else Q
    if E is None: E=Ed(Q,resp)
    else: E.Q=Q; E.h=head(Q[:,20*torch.arange(E.W,device=D)])
    W,G=E.W,E.G; g_=E.fk.g; g_.manual_seed(10**6*seed+b); rnd=lambda *a:torch.rand(*a,device=D,generator=g_); lu=lambda n,lo,hi:torch.exp(rnd(n)*np.log(hi/lo)+np.log(lo)); hh=E.h; U=torch.zeros(B,G,35,device=D); src=torch.tensor([p[1] for p in P],device=D); fid=torch.tensor([p[1]*10**6+p[2] for p in P],device=D)
    for r in range(3):
        if r==0: U=U+(rnd(B,1,1)<.3)*.6*rnd(B,1,1)*torch.randn(B,G,35,device=D,generator=g_)*SC_
        R=E.sims(clip,U,10**6*seed+10*b+r,hold=clip); e,o,c=E.lin(R,clip[:,None].expand(-1,W),1,hh); e,o=e[:,0],o[:,0]; cx=ctx(E.fk,Q,c['U'],clip.repeat_interleave(W),(torch.arange(W,device=D)*20).repeat(B),c['q'].flatten(0,1),c['v'].flatten(0,1)).view(B,W,-1)
        bw=torch.cat((R['badw'][:,1:],R['badw'][:,-1:]),1); wi=torch.arange(W,device=D)[None].expand(B,-1); ok=(bw==0)&(wi>=2)&(wi<=W-2); ci,wj=ok.nonzero(as_tuple=True); pm=torch.randperm(len(ci),device=D,generator=g_); ci,wj=ci[pm],wj[pm]; n_=len(ci)//m_*m_ if len(ci)>=m_ else 0; qx=torch.cat((U,U[:,-1:].expand(-1,8,-1)),1); Ue=torch.cat((R['U'],R['U'][:,-1:].expand(-1,8,-1)),1)
        for a in range(0,n_,m_):
            ca,wa=ci[a:a+m_],wj[a:a+m_]; S={k:(torch.stack([x[k] for x in R['ST']],1)[ca,wa-2] if k!='C' else {q:torch.stack([x['C'][q] for x in R['ST']],1)[ca,wa-2] for q in R['ST'][0]['C']}) for k in R['ST'][0]}; bb=2*wa; kn=bb[:,None]-2+torch.arange(8,device=D); kk=rnd(m_); sx=lu(m_,.15,1.)*(kk<.85); so=lu(m_,.1,.7)*(kk>.2); X=torch.randn(m_,N,8,35,device=D,generator=g_); X=(X-X.mean(1,keepdim=True))*(N/(N-1))**.5; X[...,:2]*=sx[:,None,None,None]; X[...,2:]*=so[:,None,None,None]; X0=X.clone(); ii=torch.arange(m_,device=D).repeat_interleave(N)
            V=(Ue[ca[:,None],kn][:,None]+X*SC_).flatten(0,1); z0=torch.zeros(len(ii),dtype=torch.bool,device=D)
            if FBK: # control: the run-time feedback stays on inside the branch and the edits are recorded as executed
                V=V.clone(); of=torch.zeros(len(ii),10,2,device=D); oy=torch.zeros(len(ii),10,device=D); XS=[]; RS=[]; S_=S
                for i_ in range(6):
                    cmd,rf_=on.window(Q,ca[ii],20*(wa[ii]-1)+10*i_,10+LA,V[:,i_:i_+3]); _,S_,x_=on.run(cmd,rf_,10,S_,ii if i_==0 else torch.arange(len(ii),device=D),z0,keep=10); XS.append(x_); RS.append(rf_[:,(0 if i_==0 else 1):11])
                    if E.gy: dy=yaw(x_[:,-1,3:7])-yaw(rf_[:,10,3:7]); dy=torch.atan2(dy.sin(),dy.cos()); sy=(-E.gy*(dy+oy[:,i_+1]-oy[:,i_])).clamp(-.15,.15); V[:,i_+2:,5]+=sy[:,None]; oy[:,i_+2:]+=sy[:,None]
                    d_=x_[:,-1,:2]-rf_[:,10,:2]; s_=(-E.g*(d_+of[:,i_+1]-of[:,i_])).clamp(-.15,.15); V[:,i_+2:,:2]+=s_[:,None]; of[:,i_+2:]+=s_[:,None]
                XT=torch.cat(XS,1); ref=torch.cat(RS,1); X=X+torch.cat((of[:,:8],torch.zeros(len(ii),8,3,device=D),oy[:,:8,None],torch.zeros(len(ii),8,29,device=D)),2).view(m_,N,8,35)/SC_
            else: cmd,ref=on.window(Q,ca[ii],20*(wa[ii]-1),60+LA,V); _,_,XT=on.run(cmd,ref,60,S,ii,z0)
            z=slice(23,60,4); y=XT[:,z]; rf=ref[:,1:61][:,z]; er=(on.pts(y.reshape(-1,36))-on.pts(rf.reshape(-1,36))).view(m_,N,10,14,3).clone(); er[...,:2]-=(XT[:,19,:2]-ref[:,20,:2]).view(m_,N,1,1,2); hw=hh[ca,wa]; hx,hy=hw[:,0].view(-1,1,1,1),hw[:,1].view(-1,1,1,1); er=(torch.stack((hx*er[...,0]+hy*er[...,1],-hy*er[...,0]+hx*er[...,1],er[...,2]),-1)*SQ).flatten(2)
            fall=((XT[...,2]-ref[:,1:61,2]).abs().amax(1).view(m_,N)>.25).any(1)|(er.abs().amax((1,2))>2.); x=X.clone(); x[...,:2]=x[...,:2]-X[:,:,2:3,:2]; x[...,:2]=torch.einsum('nab,npkb->npka',E.L.heads(hw),x[...,:2].clone()); x=x.flatten(2)*E.L.ok[wa].repeat_interleave(35,1)[:,None].float(); z0_=X0.clone(); z0_[...,:2]=z0_[...,:2]-X0[:,:,2:3,:2]; z0_[...,:2]=torch.einsum('nab,npkb->npka',E.L.heads(hw),z0_[...,:2].clone()); z0_=z0_.flatten(2)*E.L.ok[wa].repeat_interleave(35,1)[:,None].float(); k=~fall; er=er-er.mean(1,keepdim=True)
            buf.append([v.cpu() for v in (cx[ca,wa][k].half(),e[ca,wa][k].half(),x[k].half(),(er[k]*10).half(),fid[ca][k],torch.full((int(k.sum()),),r),z0_[k].half())]); tot+=int(k.sum())
        if r<2:
            y=[]
            for q in clip.split(32): A_=E.response({k_:v_[q] for k_,v_ in c.items()},q); E.L.build(A_,hh[q],c['sat'][q]); H,gg=E.L.normal(e[q],o[q],torch.ones(len(q),device=D),torch.ones(len(q),device=D)); y.append(E.L.solve(H,gg,torch.full((len(q),1,G),.03,device=D))[:,0])
            y=torch.cat(y); sh=y.square().mean(2,keepdim=True).sqrt(); y=y/sh.clamp(min=1.); U=U+y*SC_*(1-R['bad'])[:,None,None]
    if sum(len(x[0]) for x in buf)>=60000 or b==nb-1: torch.save([torch.cat([x[i] for x in buf]) for i in range(7)],f'{out}/{seed}_{b:05d}.pt'); buf=[]
    if b%5==4 or b==nb-1: print(b,tot,f's {time.time()-t0_:.0f} glob {float(R["glob"].log().mean().exp()):.1f} falls {100*float(R["bad"].mean()):.0f}%',flush=True)
print('JOB_OK')
