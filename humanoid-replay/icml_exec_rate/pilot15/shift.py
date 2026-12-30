"""how far one pass moves the expected command of a window: squared length of the EXPECTED elite mean in proposal units, estimated without noise bias from products of independent batches
usage: shift.py first m T out tracker(holo|hgpt) passes_before     prints delta^2 against the group size g (N=40) and the width N (g=1), Ne=9"""
import os,sys,json,time,math; sys.path[:0]=['/data/private/user8/opensource/icml_exec_rate/pilot10','/data/private/user8/opensource/icml_exec_rate/pilot8','/data/private/user8/opensource/icml_exec_rate/pilot7','/data/private/user8/opensource/icml_exec_rate/pilot11']; from p10 import *
def inten(N,ne,it=200000):
    r=np.random.default_rng(0); return float(np.mean([np.sort(r.standard_normal((it//20,N)),1)[:,-ne:].mean() for _ in range(20)]))
def d2(J_,Z,N,ne,g):
    """J_ [W,B] costs, Z [W,B,c] proposal units. candidates are cut into independent batches of N; elites by the cost summed over g windows. returns the unbiased squared length of the expected elite mean per window"""
    W,B=J_.shape; R=B//N; j=J_[:,:R*N].view(W,R,N); gw=torch.arange(W,device=D)//g; ng=int(gw.max())+1; full=torch.bincount(gw,minlength=ng)[gw]==g; s=torch.zeros(ng,R,N,device=D).index_add_(0,gw,j)[gw]; i=s.topk(ne,2,largest=False).indices; e=torch.gather(Z[:,:R*N].view(W,R,N,-1),2,i[...,None].expand(-1,-1,-1,Z.shape[2])).mean(2); a=e.sum(1); return (((a*a).sum(1)-(e*e).sum((1,2)))/(R*(R-1)))[full],((e*e).sum(2).mean(1))[full]
@torch.no_grad()
def collect(o,Q,pre,B,N=40,H=40,E_=20):
    m,T,_=Q.shape; st=torch.arange(0,T-1,E_,device=D); W=len(st); assert o.n==m*W*N; G=T//KN+1+(H+LA)//KN+2; k=H//KN+1; ke=E_//KN; U=torch.zeros(m,G,35,device=D); sd=SC_.expand(m,G,35).clone(); mid=torch.arange(m,device=D).repeat_interleave(W*N); w=torch.arange(m*W,device=D); t0=st.repeat(m); mw=torch.arange(m,device=D).repeat_interleave(W); kn=(t0//KN)[:,None]+torch.arange(k,device=D); T0=t0.repeat_interleave(N); S=None; first=(T0==0); left=torch.where(t0==0,w+W-1,w-1).repeat_interleave(N)*N; JJ=[];ZZ=[]
    for it in range(-4,pre+math.ceil(B/(N-1))):
        mu=U[mw[:,None],kn]; s_=sd[mw[:,None],kn].clone(); s_[t0>0,0]=0.; Z=torch.randn(m*W,N,k,35,device=D,generator=o.g); Z[:,0]=0.; V=mu[:,None]+s_[:,None]*Z; F_=V.flatten(0,1); cmd,ref=o.window(Q,mid,T0,H+LA,torch.cat((F_,F_[:,-1:]),1)); S0=S
        if S is not None: S['qp']=S['qp'].clone(); S['qp'][left,:2]=ref[:,0,:2]
        c,S,_=o.run(cmd,ref,H,S,left if S is not None else None,None if S is None else first,keep=E_); j=J(c,F_,E_).view(m*W,N)
        if it>=pre: # the proposal and the start states stay fixed from here on
            Z[t0>0,:,0]=0.; JJ.append(j[:,1:].cpu()); ZZ.append(Z[:,1:].flatten(2).half().cpu()); S=S0; continue
        if it<0: continue
        a,b=cem(j,V); own=kn[:,1:ke+1]; U[mw[:,None],own]=a[:,1:ke+1]; sd[mw[:,None],own]=torch.maximum(b[:,1:ke+1],.1*SC_); z=t0==0; U[mw[z],0]=a[z,0]; sd[mw[z],0]=torch.maximum(b[z,0],.1*SC_)
    return torch.cat(JJ,1)[:,:B].view(m,W,-1),torch.cat(ZZ,1)[:,:B].view(m,W,B,-1)
if __name__=='__main__':
    first,m,T=map(int,sys.argv[1:4]); out,trk,pre=sys.argv[4],sys.argv[5],int(sys.argv[6]); B=640; Q=fresh(first,m,T)
    if trk=='hgpt':
        from hg import HTTC,ema; Cl=HTTC; Q=ema(Q)
    else: Cl=TTC
    W=len(range(0,T-1,20)); k=max(1,int(os.environ.get('CAP',8192))//(W*40)); o=Cl(k*W*40); GS=[1,2,5,10,25,50]; NS=[20,40,80,160]; rg={g:[] for g in GS}; rn={n:[] for n in NS}; tot=[]; t0=time.time()
    for s in range(0,m,k):
        y=Q[s:s+k]; c=len(y); y=torch.cat((y,y[:1].expand(k-c,-1,-1))); JJ,ZZ=collect(o,y,pre,B)
        for i in range(c):
            j,z=JJ[i].to(D),ZZ[i].to(D).float()
            for g in GS: a,b=d2(j,z,40,9,g); rg[g].append(float(a.mean())); tot+=[float(b.mean())] if g==1 else []
            for n in NS: rn[n].append(float(d2(j,z,n,9,1)[0].mean()))
        print('clips',s+c,f's {time.time()-t0:.0f}',flush=True)
    A=np.array([rg[g] for g in GS]); F=np.array([rn[n] for n in NS]); r=np.random.default_rng(0); I=[r.integers(0,m,m) for _ in range(4000)]; ci=lambda f:np.quantile([f(i) for i in I],[.025,.975]); json.dump(dict(GS=GS,NS=NS,g=A.tolist(),n=F.tolist(),total=tot),open(out+'.json','w')); c40=inten(40,9)
    print(f'total squared move of one batch {np.mean(tot):.2f} (bound on the expected part {2*np.log(40/9):.2f}, best possible {c40**2:.2f})')
    for q,g in enumerate(GS): x=ci(lambda i:g*A[q,i].mean()/A[0,i].mean()); print(f'g {g:2d}: delta^2 {A[q].mean():.4f}  bound {2*np.log(40/9)/g:.3f}  g*delta^2/delta^2(1) {g*A[q].mean()/A[0].mean():.2f} [{x[0]:.2f},{x[1]:.2f}]')
    sl=lambda i:np.polyfit(np.log(GS),np.log(np.maximum(A[:,i].mean(1),1e-6)),1)[0]; x=ci(sl); print(f'slope of log delta^2 against log g {sl(np.arange(m)):.3f} [{x[0]:.3f},{x[1]:.3f}]  (law: -1)')
    for q,n in enumerate(NS): x=ci(lambda i:F[q,i].mean()/F[1,i].mean()); print(f'N {n:3d}: delta^2 {F[q].mean():.4f}  ratio to N=40 {F[q].mean()/F[1].mean():.2f} [{x[0]:.2f},{x[1]:.2f}]  selection intensity law {(inten(n,9)/c40)**2:.2f}  log law {np.log(n/9)/np.log(40/9):.2f}  proportional to N {n/40:.2f}')
    print('JOB_OK')