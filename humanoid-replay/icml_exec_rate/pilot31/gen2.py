"""response data in the way the editor uses the response: 8 s replays with run-time feedback, all knots dithered, around commands that the editor itself produces (0, 1, 2 joint steps), plus random edits.
per window: context (reference, state, executed edits), the error vector of the undithered replay, and for N replays the executed edits relative to the knot at the window start and the start-reset error change.
usage: gen2.py outdir seed batches resp      env TRK, SRCS=A:.4,H:.3,L:.3 (AMASS train, HumanTracker train part, LAFAN1 design half)"""
import sys; A=sys.argv; sys.argv=['x']; from core import *; sys.argv=A
out,seed,nb=A[1],int(A[2]),int(A[3]); resp=A[4]; B,N,T=int(os.environ.get('GB','128')),16,400; rg=np.random.default_rng(1000+seed); L0='/home/user8/borderline_run_storage/'; os.makedirs(out,exist_ok=True)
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
buf=[]; tot=0; t0_=time.time(); E=None; mid=torch.arange(B,device=D).repeat_interleave(N)
for b in range(nb):
    P=[piece() for _ in range(B)]; Q=torch.tensor(np.stack([p[0] for p in P])).to(D); Q[...,:2]-=Q[:,:1,:2].clone(); Q=ema(Q) if HG else Q
    if E is None: E=Ed(Q,resp,*((0.,0.) if os.environ.get('G0','1')=='1' else (None,None))) # no run-time feedback: it would shift the command against the error of the same window, and the regression would learn this reversed cause
    else: E.Q=Q; E.h=head(Q[:,20*torch.arange(E.W,device=D)])
    W,G=E.W,E.G; g_=E.fk.g; g_.manual_seed(10**6*seed+b); rnd=lambda *a:torch.rand(*a,device=D,generator=g_); lu=lambda lo,hi:torch.exp(rnd(B)*np.log(hi/lo)+np.log(lo)); clip=torch.arange(B,device=D); hh=E.h
    U=torch.zeros(B,G,35,device=D)
    for r in range(3):
        if r==0: U=U+(rnd(B,1,1)<.3)*.6*rnd(B,1,1)*torch.randn(B,G,35,device=D,generator=g_)*SC_
        s=torch.where((rnd(B)<.25)[:,None],torch.stack((lu(.2,1.),0*lu(.1,.6)),1),torch.stack((lu(.2,1.),lu(.1,.7)),1)); X=torch.randn(B,N,G,35,device=D,generator=g_); X[...,:2]*=s[:,0,None,None,None]; X[...,2:]*=s[:,1,None,None,None]; X[:,0]=0
        R=E.sims(mid,(U[:,None]+X*SC_).flatten(0,1),10**6*seed+10*b+r); e=E.allerr(R,hh,B).transpose(1,2); c=E.lin(R,(clip*N)[:,None].expand(-1,W),1,hh)[2]; o=R['off'].view(B,N,-1,2)[:,:,E.kw].mean(1); f=E.feats(((R['U'].view(B,N,G,35)-c['U'][:,None])/SC_).flatten(0,1),hh.repeat_interleave(N,0)).view(B,N,W,280).transpose(1,2)
        bw=R['badw'].view(B,N,W); nx=torch.cat((bw[:,:,1:],bw[:,:,-1:]),2); ok=(nx.sum(1)==0)&(e.abs().amax((2,3))<1.5); cx=ctx(E.fk,Q,c['U'],clip.repeat_interleave(W),(torch.arange(W,device=D)*20).repeat(B),c['q'].flatten(0,1),c['v'].flatten(0,1)).view(B,W,-1); src=torch.tensor([p[1] for p in P],device=D)[:,None].expand(-1,W); fid=torch.tensor([p[1]*10**6+p[2] for p in P],device=D)[:,None].expand(-1,W); i=ok.nonzero(as_tuple=True)
        buf.append([x.cpu() for x in (cx[i].half(),e[i][:,0].half(),f[i].half(),(e[i]*10).half(),fid[i],torch.full((len(i[0]),),r))]); tot+=len(i[0])
        if r<2: # joint step of the present response from the mean error of the group
            em=e.mean(2); A_=E.response(c,clip); E.L.build(A_,hh,c['sat']); H,gg=E.L.normal(em,o,torch.ones(B,device=D),torch.ones(B,device=D)); y=E.L.solve(H,gg,torch.full((B,1,G),.03,device=D))[:,0]; sh=y.square().mean(2,keepdim=True).sqrt(); y=y/sh.clamp(min=1.); U=U+y*SC_*(1-R['bad'].view(B,N).mean(1)[:,None,None])
    if len(buf)>=30 or b==nb-1: torch.save([torch.cat([x[i] for x in buf]) for i in range(6)],f'{out}/{seed}_{b:05d}.pt'); buf=[]; print(b,tot,f's {time.time()-t0_:.0f} glob {float(R["glob"].log().mean().exp()):.1f} falls {100*float(R["bad"].mean()):.0f}%',flush=True)
print('JOB_OK')
