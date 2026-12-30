"""Editing a command from error trajectories of WHOLE replays.
One replay of a motion costs 20 control steps per window (0.4 s) and returns the error vector of every window and the horizontal offset at every window start.
Each iteration: replay L candidate commands M times each (with the run-time feedback of the judge) -> keep the best command of the clip -> linearise around its replays -> joint damped least squares for all knots -> new candidates.
The linear model: learned response of a window's error to the eight knots around it + exact recursion of offset and run-time feedback.
"""
import os,sys,time,json,math
P_='/data/private/user8/opensource/icml_exec_rate/'
sys.path[:0]=[P_+'pilot31',P_+'pilot29',P_+'pilot28',P_+'pilot27',P_+'pilot8',P_+'pilot24',P_+'pilot23',P_+'pilot20',P_+'pilot10',P_+'pilot11']
_a=sys.argv; sys.argv=['x','r','n','o']; os.environ.setdefault('FAST','1')
from rj import *            # D, KN, LA, SC_, TTC, JR, ctx, head, rotxy, q2m, WV, SUB
from fbr import yaw,replay
if os.environ.get('PLANT'): import env as _E,plant; plant.apply(_E)
if os.environ.get('CPU'): import env as _E,cpu; cpu.apply(_E)
sys.argv=_a
SQ=WV.sqrt().view(10,14,3)  # square roots of the error weights
sc=float(SC_[0])

@torch.no_grad()
def sim(o,Q,mid,U,g,gy,seed,noise=1e-3,hold=None):
    """whole replays with run-time feedback. Q [m,T,36], mid [n] motion of every robot, U [n,G,35] its command edit.
    returns error of the 14 points at frames 0,4,8.. [n,F,14,3] (world axes), offset at the knots [n,K,2], states at window starts, executed edits, scores"""
    m,T,_=Q.shape; n=len(mid); assert o.n==n; o.g.manual_seed(seed); G=U.shape[1]; U=torch.cat((U,torch.zeros(n,6,35,device=D)),1).clone()
    off=torch.zeros(n,G+8,2,device=D); offy=torch.zeros(n,G+8,device=D); z=torch.zeros(n,dtype=torch.long,device=D); ids=torch.arange(n,device=D); S=None
    XX=[]; q0=Q[mid,0]; Qs=[q0]; Vs=[torch.zeros(n,35,device=D)]; sat=[]; bads=[]; ST=[]; bad=torch.zeros(n,dtype=torch.bool,device=D)
    for t0 in range(0,T-1,KN):
        b=t0//KN; cmd,ref=o.window(Q,mid,z+t0,KN+LA,U[:,b:b+3]); _,S,X=o.run(cmd,ref,KN,S,None if S is None else ids,None if S is None else z.bool(),keep=KN,noise=noise if S is None else 0.)
        if hold is not None and t0//KN%2==1: ST.append({k:(v[hold].clone() if k!='C' else {a:b_[hold].clone() for a,b_ in v.items()}) for k,v in S.items()})   # full state at the start of every window
        XX.append(X); Qs.append(S['qp'].clone()); Vs.append(torch.nan_to_num(S['qv']).clamp(-50,50)); k=b+1
        bads.append(bad.clone()); bad|=(((X[:,:,2]-ref[:,1:KN+1,2]).abs()>.25)|((q2m(X[:,:,3:7])[...,2,:]*q2m(ref[:,1:KN+1,3:7])[...,2,:]).sum(-1)<np.cos(1.))).any(1)
        if gy: dy=yaw(X[:,-1,3:7])-yaw(ref[:,KN,3:7]); dy=torch.atan2(dy.sin(),dy.cos()); sy=(-gy*(dy+offy[:,k+1]-offy[:,k])).clamp(-.15,.15); U[:,k+2:,5]+=sy[:,None]; offy[:,k+2:]+=sy[:,None]
        d=X[:,-1,:2]-ref[:,KN,:2]; s=-g*(d+off[:,k+1]-off[:,k]); sat.append((s.abs()<.15).float()); s=s.clamp(-.15,.15); U[:,k+2:,:2]+=s[:,None]; off[:,k+2:]+=s[:,None]
    X=torch.cat((q0[:,None],torch.cat(XX,1)),1)[:,:T]; R=Q[mid]        # frames 0..T-1
    dp=[]
    for i in range(0,n,64): a,r=X[i:i+64],R[i:i+64]; f=slice(0,T,2); pa=o.pts(a[:,f].reshape(-1,36)).view(len(a),-1,14,3); pr=o.pts(r[:,f].reshape(-1,36)).view(len(a),-1,14,3); dp.append(pa-pr)
    E=torch.cat(dp); ro=(X[:,::2,:2]-R[:,::2,:2]); el=E.clone(); el[...,:2]-=ro[:,:,None]; ff=slice(1,None)
    # the metric of the paper takes every second frame from 1 on, here from 2 on
    gl=100*E[:,ff].norm(dim=-1).mean((1,2)); lo=100*el[:,ff].norm(dim=-1).mean((1,2))
    return dict(E=E[:,::2].clamp(-3,3),off=(X[:,::KN,:2]-R[:,::KN,:2]).clamp(-3,3),q=torch.stack(Qs,1),v=torch.stack(Vs,1),U=U[:,:G],glob=gl,loc=lo,bad=bad.float(),badw=torch.stack(bads[2::2]+[bad],1).float(),sat=torch.stack(sat,1),ST=ST)

def winerr(E,off,h):
    """E [n,F,14,3] at frames 4i, off [n,K,2] at frames 10k, h [n,W,2] headings -> error vectors with the start offset removed [n,W,10,14,3] in heading axes, mask of samples inside the motion [W,10]"""
    n,F=E.shape[:2]; W=h.shape[1]; i=5*torch.arange(W,device=D)[:,None]+torch.arange(1,11,device=D); ok=(i<F).float(); e=E[:,i.clamp(max=F-1)].clone(); o=off[:,2*torch.arange(W,device=D)]
    e[...,:2]-=o[:,:,None,None]; hx,hy=h[:,:,0].view(n,W,1,1),h[:,:,1].view(n,W,1,1)
    return torch.stack((hx*e[...,0]+hy*e[...,1],-hy*e[...,0]+hx*e[...,1],e[...,2]),-1),ok

@torch.no_grad()
def jac(A,h,sat,G,g):
    """one motion. A [W,280,420] response (heading axes, units SC_), h [W,2], sat [K-1,2] (0 where the feedback was clamped), G knots.
    returns J [W,420,G*35] : change of the (weighted) error vector with the start offset removed; O [W,2,G*35] : change of the offset at the window start (world axes, m)"""
    W=len(A); n=G*35; Rh=torch.stack((torch.stack((h[:,0],h[:,1]),-1),torch.stack((-h[:,1],h[:,0]),-1)),1)  # world -> heading [W,2,2]
    At=A.transpose(1,2).view(W,10,14,3,8,35)                                                      # d e / d knots(heading axes)
    pel=(At[:,:,:,:2]/SQ[None,:,:,:2,None,None]).mean(2)                                          # mean of the points, horizontal, [W,10,2,8,35] in m
    pel=torch.einsum('wba,wsbkc->wsakc',Rh,pel)                                                   # output to world axes
    def inw(M): M=M.clone(); M[...,:2]=torch.einsum('w...c,wcd->w...d',M[...,:2],Rh); return M     # knots given in world axes
    pel=inw(pel); Aw=inw(At.flatten(1,3))
    Ro=torch.zeros(2*W+3,2,n,device=D); Rf=torch.zeros(G+12,2,n,device=D)                          # rows of offset at knot k and of cumulated shift of knot k (m)
    def ux(m):  # executed horizontal edit of knot m, rows in m
        r=Rf[m].clone()
        if 0<=m<G: r[0,m*35]+=sc; r[1,m*35+1]+=sc
        return r
    rs=torch.zeros(2,n,device=D)
    # moving the whole command and the robot moves the error along with it, so the response sees horizontal edits only relative to the knot at the window start (exact invariance; a learned response has it only approximately, and the error would grow along the motion)
    def act(P,b,last):  # P [r,8,35] -> [r,n]
        r=torch.zeros(P.shape[0],n,device=D); u0=ux(b)
        for i in range(last+1):
            q=b-2+i
            if 0<=q<G: r[:,q*35+2:q*35+35]+=P[:,i,2:]
            if q>=0: r+=P[:,i,:2]@((ux(q) if q<G+10 else Rf[-1])-u0)/sc
        return r
    for j in range(W):
        b=2*j
        for k,P,last in ((b+1,(pel[j,1]+pel[j,2])/2,4),(b+2,pel[j,4],5)):
            Ro[k]=Ro[b]+act(P,b,last); sk=-g*(Ro[k]+rs)
            if k-1<len(sat): sk=sk*sat[k-1][:,None]
            Rf[k+2:]+=sk; rs=sk
    J=torch.stack([act(Aw[j],2*j,7) for j in range(W)])
    return J,Ro[2*torch.arange(W,device=D)]

def ctxs(o1,Q,R,W):
    """state input of the response network for all windows of all motions; R: replay used as linearisation point (one robot per motion)"""
    m=len(Q); mw=torch.arange(m,device=D).repeat_interleave(W); t0=(torch.arange(W,device=D)*20).repeat(m); k=2*torch.arange(W,device=D)
    return ctx(o1,Q,R['U'],mw,t0,R['q'][:,k].flatten(0,1),R['v'][:,k].flatten(0,1))

def pick(R,i): return {k:v[i] for k,v in R.items()}

def normal(J,O,e,o,ok,h,wg,wl=1.):
    """normal equations of  wl*sum|e+Jx|^2 + wg*sum|e+Jx+offset|^2 ; e [W,420] weighted, o [W,2] world"""
    W=len(e); Rh=torch.stack((torch.stack((h[:,0],h[:,1]),-1),torch.stack((-h[:,1],h[:,0]),-1)),1); w=ok[:,:,None,None].expand(-1,-1,14,3).reshape(W,420)
    P=torch.zeros(10,14,3,2,device=D); P[:,:,0,0]=SQ[...,0]; P[:,:,1,1]=SQ[...,1]; P=P.view(420,2); PO=torch.einsum('ia,wab->wib',P,Rh)   # world offset -> weighted error
    H=0.; g=0.
    for c,Jc,rc in ((wl,J,e),(wg,J+PO@O,e+(PO@o[:,:,None])[:,:,0])):
        if c: Jw=(Jc*w[:,:,None]).flatten(0,1); H=H+c*(Jw.T@Jw); g=g+c*(Jw.T@(rc*w).flatten())
    return H,g
def lsolve(H,g,ls):
    """x for several dampings; double precision (the offset rows make H badly conditioned)"""
    A=H.double(); A=(A+A.T)/2; O=[]
    for l in ls:
        B=A.clone(); B.diagonal().add_(l); c,i=torch.linalg.cholesky_ex(B)
        if int(i): print('   not positive definite, max diag',float(H.diagonal().max()),flush=True); B.diagonal().add_(1e-5*float(H.diagonal().max())); c=torch.linalg.cholesky(B)
        O.append(-torch.cholesky_solve(g.double()[:,None],c)[:,0].float())
    return torch.stack(O)
