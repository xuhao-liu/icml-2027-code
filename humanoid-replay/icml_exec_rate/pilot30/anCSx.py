"""the analysis of anC.py for test S: ONE nonnegative quadratic per window (k=8, fitted to 2048 new rollouts of tau=-1 and tau=+1), theorem 1(a) as an equality at the scale of each of the ten proposals (k=4 uses the first four coordinates of the same quadratic). usage: anCS.py HS ../pilot29/S [com]"""
import sys,glob,torch,numpy as np; from psd import psd; torch.set_num_threads(24)
exec(open('refL3_fc.py').read().split('def tilt')[1].join(['def tilt','']))
Hs=[torch.load(f,weights_only=False) for f in sorted(glob.glob(sys.argv[1]+'_[0-9][0-9].pt'))]; Ts=[torch.load(f,weights_only=False) for f in sorted(glob.glob(sys.argv[2]+'_[0-9][0-9].pt'))][:len(Hs)]; COM='com' in sys.argv; ok=[a['J0']<.1 for a in Ts]; who=np.concatenate([[i]*int(o.sum()) for i,o in enumerate(ok)]); Ns=[2**j for j in range(13)]; n=len(Hs); k=8
J=torch.cat([a['J0'][o] for a,o in zip(Hs,ok)]).double(); JT=torch.cat([a['J0'][o] for a,o in zip(Ts,ok)]).double(); W_=len(J); I=torch.eye(k).double(); QS=[(kk,t) for kk in(4,8) for t in(-1.,-.5,0.,.5,1.)]
G={kk:(torch.cat([a['step'][o][:,i] for a,o in zip(Ts,ok)]).double()/JT).numpy() for i,kk in enumerate((4,8))}
sd={q:torch.cat([a['sd'][q][o] for a,o in zip(Hs,ok)]).double() for q in QS}; un=sd[(8,0.)]; Lq={q:torch.diag_embed(sd[q]/un[:,:q[0]]) for q in QS}
g=lambda q,key:torch.cat([a['fit'][q][key][o] for a,o in zip(Hs,ok)]).double()
def mat(c,b,H): S=torch.zeros(len(c),k+1,k+1).double(); S[:,0,0]=c; S[:,0,1:]=b/2; S[:,1:,0]=b/2; S[:,1:,1:]=H; return S
def blk(L): kk=L.shape[2]; M=torch.zeros(len(L),k+1,kk+1).double(); M[:,0,0]=1; M[:,1:1+L.shape[1],1:]=L; return M
FA=[(8,-1.),(8,1.)]; free={q:mat(g(q,'c'),g(q,'b'),g(q,'H')) for q in FA}
tr=lambda A:torch.diagonal(A,dim1=1,dim2=2).sum(1)
def dist(S,S0): d=S-S0; return (d[:,0,0]+tr(d[:,1:,1:]))**2+4*d[:,0,1:].square().sum(1)+2*d[:,1:,1:].square().sum((1,2))
def gr(d): t=d[:,0,0]+tr(d[:,1:,1:]); o=4*d.clone(); o[:,0,0]=2*t; o[:,1:,1:]+=2*t[:,None,None]*I; return o
def pool(it=6000):
    a_,b_=FA; Lb=torch.linalg.cholesky((Lq[a_]@Lq[a_].transpose(1,2)+Lq[b_]@Lq[b_].transpose(1,2))/2); M={q:blk(torch.linalg.solve_triangular(Lb,Lq[q],upper=False)) for q in free}; sc=torch.stack([free[q].abs().amax((1,2)) for q in free]).amax(0)[:,None,None]; lip=sum(22*torch.linalg.matrix_norm(M[q],2)**4 for q in free)[:,None,None]
    f=lambda S:sum(M[q]@gr(M[q].transpose(1,2)@S@M[q]-free[q]/sc)@M[q].transpose(1,2) for q in free)
    def pr(S): l,V=torch.linalg.eigh((S+S.transpose(1,2))/2); return (V*l.clamp(min=0)[:,None])@V.transpose(1,2)
    x=pr(sum(torch.linalg.solve(M[q].transpose(1,2),torch.linalg.solve(M[q].transpose(1,2),free[q]/sc).transpose(1,2)) for q in free)/2); y=x; a=1.
    for i in range(it): x1=pr(y-f(y)/lip); a1=(1+(1+4*a*a)**.5)/2; y=x1+(a-1)/a1*(x1-x); d=float((x1-x).abs().max()); x,a=x1,a1
    B=blk(torch.linalg.inv(Lb)); return B.transpose(1,2)@(x*sc)@B,d
P,dl=pool(); FL=1e-4
if COM: l_,V_=torch.linalg.eigh(P[:,1:,1:]); fl_=FL*l_.mean(1,keepdim=True); P=P.clone(); P[:,1:,1:]=(V_*torch.maximum(l_,fl_)[:,None])@V_.transpose(1,2); print('raised',float((l_<fl_).double().mean())); FL=1e-12
com={q:blk(Lq[q]).transpose(1,2)@P@blk(Lq[q]) for q in QS}
def r2(S,q): v=(free[q][:,0,1:].square().sum(1)*4+2*free[q][:,1:,1:].square().sum((1,2))); r=g(q,'r2'); vy=v/r; return 1-((1-r)*vy+dist(S,free[q]))/vy
print('clips',n,'windows',W_,'pooled fit, last change %.1e'%dl); [print(' R2 median',q,'free %.3f'%g(q,'r2').median(),'one cost %.3f'%r2(com[q],q).median()) for q in free]
def spec(S):
    p,V=torch.linalg.eigh(S[:,1:,1:]); p=torch.maximum(p,FL*p.clamp(min=0).mean(1,keepdim=True)); bv=(V.transpose(1,2)@(2*S[:,0,1:])[:,:,None])[:,:,0]; return p,bv.square()/(4*p),S[:,0,0]
def bound(S): p,u2,c=spec(S); return torch.stack([(c-u2.sum(1)+tilt(u2,p,float(np.log(N)-1+1/N)))/J for N in Ns],1).numpy()
def exact(S,L=32768,seed=0):
    p,u2,c=spec(S); kk=p.shape[1]; f=c-u2.sum(1); i=torch.arange(L+1).double()/L; wt=torch.stack([(1-i[:-1])**N-(1-i[1:])**N for N in Ns]).float(); g_=torch.Generator().manual_seed(seed); o=[]
    for a in range(0,W_,20): z=torch.randn(len(p[a:a+20]),L,kk,generator=g_); D=((z*p[a:a+20,None].sqrt().float()+u2[a:a+20,None].sqrt().float())**2).sum(2).sort(1).values; o.append((f[a:a+20,None]+(D@wt.T).double())/J[a:a+20,None])
    return torch.cat(o).numpy()
M={('m',q):(torch.cat([a['meas'][q][o] for a,o in zip(Ts,ok)]).double()/JT[:,None]).numpy() for q in QS}
for q in QS: M[('b',q)]=bound(com[q]); M[('e',q)]=exact(com[q])
def nst(c,t):
    x=np.log(c); y=np.log(t)
    for i in range(len(c)-1):
        if x[i]>=y>=x[i+1]: return i+(x[i]-y)/(x[i]-x[i+1])
    return 0. if y>x[0] else 12.5
W=[np.flatnonzero(who==i) for i in range(n)]; r=np.random.default_rng(0); IX=[np.concatenate([W[i] for i in r.integers(0,n,n)]) for _ in range(1000)]; al=np.arange(W_)
def ci(f): a=f(al); B=np.array([f(i) for i in IX]); return '%.2f [%.2f, %.2f]'%(a,*np.quantile(B,(.05,.95)))
L=lambda s,q,i:np.log(M[(s,q)][i].mean(0)); bits=lambda s,q,i:nst(M[(s,q)][i].mean(0),G[q[0]][i].mean())
for q in QS: print(q,'G %.3f'%G[q[0]].mean(),'bits measured',ci(lambda i:bits('m',q,i)),'bound',ci(lambda i:bits('b',q,i)),'sim',ci(lambda i:bits('e',q,i)),'| curve error bound',ci(lambda i:100*np.abs(L('b',q,i)-L('m',q,i)).mean()),'sim',ci(lambda i:100*np.abs(L('e',q,i)-L('m',q,i)).mean()),'bound under sim %.2f'%(100*(L('e',q,al)-L('b',q,al)).mean()))
cen=lambda v:v-v.mean(0,keepdims=True)
for s in('b','e'):
    val=lambda i,s=s:np.mean([abs(bits(s,q,i)-bits('m',q,i)) for q in QS]); shp=lambda i,s=s:np.mean([np.abs(cen(np.array([bits(s,(kk,t),i) for t in(-1.,-.5,0.,.5,1.)]))-cen(np.array([bits('m',(kk,t),i) for t in(-1.,-.5,0.,.5,1.)]))).mean() for kk in(4,8)])
    lev=lambda i,s=s:100*np.mean([np.abs(L(s,q,i)-L('m',q,i)).mean() for q in QS]); con=lambda i,s=s:100*np.mean([np.abs(cen(np.stack([L(s,(kk,t),i) for t in(-1.,-.5,0.,.5,1.)]))-cen(np.stack([L('m',(kk,t),i) for t in(-1.,-.5,0.,.5,1.)]))).mean() for kk in(4,8)])
    print({'b':'bound','e':'simulated'}[s],'value error',ci(val),'shape effect error',ci(shp),'level error',ci(lev),'contrast error',ci(con))
print('no effect: contrast %.2f'%(100*np.mean([np.abs(cen(np.stack([L('m',(kk,t),al) for t in(-1.,-.5,0.,.5,1.)]))).mean() for kk in(4,8)])))
import json; json.dump({f'{s}_{q[0]}_{q[1]:g}':v.mean(0).tolist() for (s,q),v in M.items()}|{f'G{kk}':float(v.mean()) for kk,v in G.items()},open(sys.argv[1]+'_common.json','w'))

# exchange of spectrum and alignment between tau=-1 and tau=+1, eigenvalues and shares ordered by size of the eigenvalue
for kk in(4,8):
    a_,b_=(kk,-1.),(kk,1.); sp={q:spec(com[q]) for q in(a_,b_)}; D0={q:sp[q][1].sum(1) for q in sp}; fc=sp[a_][2]-D0[a_]
    cur=lambda s,a:torch.stack([(fc+tilt(D0[a_][:,None]*sp[a][1]/D0[a][:,None],sp[s][0],float(np.log(N)-1+1/N)))/J for N in Ns],1).numpy()
    E={(s,a):cur(s,a) for s in sp for a in sp}; Le=lambda s,a,i:np.log(E[(s,a)][i].mean(0))
    print('exchange k',kk,'x100, tau -1 minus +1: total',ci(lambda i:100*(Le(a_,a_,i)-Le(b_,b_,i)).mean()),'measured',ci(lambda i:100*(L('m',a_,i)-L('m',b_,i)).mean()),'| spectrum',ci(lambda i:50*(Le(a_,b_,i)-Le(b_,b_,i)+Le(a_,a_,i)-Le(b_,a_,i)).mean()),'(orders %.1f, %.1f)'%(100*(Le(a_,b_,al)-Le(b_,b_,al)).mean(),100*(Le(a_,a_,al)-Le(b_,a_,al)).mean()),'| alignment',ci(lambda i:50*(Le(b_,a_,i)-Le(b_,b_,i)+Le(a_,a_,i)-Le(a_,b_,i)).mean()),'(orders %.1f, %.1f)'%(100*(Le(b_,a_,al)-Le(b_,b_,al)).mean(),100*(Le(a_,a_,al)-Le(a_,b_,al)).mean()),'D0 equal up to %.1e'%float((D0[a_]/D0[b_]-1).abs().max()),'condition number median',[round(float((sp[q][0][:,-1]/sp[q][0][:,0]).median()),1) for q in sp],'top share of trace',[round(float((sp[q][0][:,-1]/sp[q][0].sum(1)).mean()),2) for q in sp],'top share of D0',[round(float((sp[q][1][:,-1]/D0[q]).mean()),2) for q in sp])
