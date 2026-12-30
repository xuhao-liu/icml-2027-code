"""search and joint learned step in one pass: every candidate returns its error trajectory, so the mean error of the elites gives the next joint step without any further simulation.
pass: centre U with error E -> joint steps X_l for a ladder of dampings -> N candidates per window = U + X_l + spread noise (the first L without noise) -> elites -> new owned knots, new E = mean elite error; start states come from the best candidate of the left neighbour"""
import os,sys; P_='/data/private/user8/opensource/icml_exec_rate/'; sys.path[:0]=[P_+'pilot20']; os.environ.setdefault('FAST','1')
from rj import *
def fuse(o1,oN,Q,p,N,rp,lams,wg=.2,sp=.5,dec=1.,ne=None,warm=6,far=0):
    """far: how many noise-free ladder candidates to keep (default all)"""
    m,T,_=Q.shape; w1=Win(o1,Q,1); w=Win(oN,Q,N); G,W,n=w.G,w.W,m*w.W; L=len(lams); U=torch.zeros(m,G,35,device=D); ar=torch.arange(n,device=D); lf=torch.where(w.t0==0,ar,ar-1); z1=torch.zeros(n,1,w1.k,35,device=D); w1.H=20; [w1.run(U,z1) for _ in range(warm-1)]; w1.H=40; S0=w1.S; c,E=runx(w1,U,z1); S=w1.S; E=E[:,0]*WV.sqrt(); w.S=sub(S,ar.repeat_interleave(N)); best=torch.zeros(n,dtype=torch.long,device=D); ne=ne or max(2,round(N*9/40)); tr=[float(score_cost(c).mean())]
    for it in range(p):
        q,v=S['qp'][lf].clone(),S['qv'][lf].clone(); f=w.t0==0; q[f]=Q[:,0]; v[f]=0.; A=rp(ctx(oN,Q,U,w.mw,w.t0,q,v)); HH,gg=asm(A,E,w.h,W,G)
        if wg: H2,g2,_=drift(A,w.h,W,G,U,S,Q,wg); HH=HH+H2; gg=gg+g2
        X=torch.stack([solve(HH,gg,l) for l in lams],1).view(m,L,G,35)*SC_; Xw=X[w.mw[:,None,None],torch.arange(L,device=D)[None,:,None],w.kn[:,None]] # [n,L,k,35]
        j=torch.arange(N,device=D)%L; s_=sp*dec**it; z=s_*torch.randn(n,N,w.k,35,device=D,generator=oN.g)*w.free[:,None]; z[:,:L]=0.; dz=Xw[:,j]*w.free[:,None]+z*SC_
        w.left=torch.where(w.t0==0,(ar+W-1)*N,(ar-1)*N+best[lf]).repeat_interleave(N); c,EN=runx(w,U,dz); y=score_cost(c); i=y.topk(ne,1,largest=False).indices; best=i[:,0]; EN=EN*WV.sqrt(); K=U[w.mw[:,None],w.kn]+torch.gather(dz,1,i[:,:,None,None].expand(-1,-1,w.k,35)).mean(1); U=w.own(U,K); E=torch.gather(EN,1,i[:,:,None].expand(-1,-1,420)).mean(1); S=sub(w.S,ar*N+best); tr.append(float(y.gather(1,i).mean()))
    print('   mean cost of the elites by pass, cm^2',' '.join(f'{1e4*v:.1f}' for v in tr),flush=True); return U
