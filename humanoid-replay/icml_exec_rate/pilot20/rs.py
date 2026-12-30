"""search by rate-limited Gauss-Newton steps with a learned response. usage: rs.py first m T out passes arm ...
arm = resp:R:lam[:f1,f2,..][@k]   resp = a file rn*.pt (network) or a*.pt (pooled); R = cap on |x|^2/(2 ln 2) bits of one step (x in units of the proposal spread); lam = least damping in 1e-4 m^2;
  f = radii tried as separate candidates (0 always included; best per window kept), default one candidate = the step itself, taken unconditionally;  k = refresh passes (20 steps, one world per window), default 3
reported: rms window cost with settled start states after every update; world-steps per window and pass include refreshes"""
import os; from gd import *; from rn import loadnet
class Resp:
    def __init__(s,f):
        s.net=loadnet(f) if f[:2]=='rn' else None; s.A=None if s.net else torch.load(f)['A'].to(D)
    def __call__(s,c):
        with torch.no_grad(): return s.net(c)/30 if s.net else s.A.expand(len(c),-1,-1)
def step(A,e,rad,lam):
    """min |e + x A|^2 + l |x|^2 with l >= lam and |x| <= rad. A [n,140,420], e [n,420]"""
    l,V=torch.linalg.eigh(A@A.transpose(1,2)); l=l.clamp(min=0); g=(V.transpose(1,2)@(A@e[:,:,None]))[:,:,0]; lo=torch.full((len(e),),np.log(lam),device=D); hi=torch.full_like(lo,np.log(1e3)); f=lambda t:(g/(l+t.exp()[:,None])).norm(dim=1); inside=f(lo)<=rad
    for _ in range(40): mid=(lo+hi)/2; b=f(mid)>rad; lo=torch.where(b,mid,lo); hi=torch.where(b,hi,mid)
    t=torch.where(inside,torch.full_like(hi,np.log(lam)),hi); return -(V@(g/(l+t.exp()[:,None]))[:,:,None])[:,:,0]
def srch6(oo,Q,p,arm,warm=6,ev=True,hook=None):
    a,_,k=arm.partition('@'); REF=int(k or 3); x=a.split(':'); rp=Resp(x[0]); rad=(2*np.log(2)*float(x[1]))**.5; lam=float(x[2])*1e-4; fs=[0.]+[float(v) for v in x[3].split(',')] if len(x)>3 else None; N=len(fs) if fs else 1; w1=Win(oo[1],Q,1); wN=Win(oo[N],Q,N) if N>1 else None; n=w1.m*w1.W; ar=torch.arange(n,device=D); U=torch.zeros(w1.m,w1.G,35,device=D); z1=torch.zeros(n,1,w1.k,35,device=D); C=[]
    def settle(S,k):
        w1.S=S
        for _ in range(k): w1.run(U,z1)
        return w1.S
    S=settle(None,warm)
    for it in range(p+1):
        if ev: w1.S=settle(S,8); C.append(w1.run(U,z1).mean(-1)[:,0].view(w1.m,w1.W).cpu())
        if it==p: break
        S=settle(S,REF); cx=context(oo[1],w1,U,S); w1.S=S; c,E=runx(w1,U,z1); S=w1.S; A=rp(cx); xs=step(A,E[:,0]*WV.sqrt(),rad,lam); st=torch.cat((torch.zeros(n,35,device=D),xs),1).view(n,1,w1.k,35)
        if fs: z=rotxy(st*torch.tensor(fs,device=D)[None,:,None,None],w1.h,True); wN.S=sub(S,ar.repeat_interleave(N)); y=score_cost(wN.run(U,z*SC_)); d=z[ar,y.argmin(1)]
        else: d=rotxy(st,w1.h,True)[:,0]
        U=w1.own(U,U[w1.mw[:,None],w1.kn]+d*SC_)
        if hook: hook(it,U)
    return (torch.stack(C) if ev else None),U
if __name__=='__main__':
    first,m,T=map(int,sys.argv[1:4]); out=sys.argv[4]; p=int(sys.argv[5]); Q=fresh(first,m,T); W=len(range(0,T-1,20)); cap=int(os.environ.get('CAP',4096)); res={}; t0=time.time()
    for a in sys.argv[6:]:
        x=a.partition('@')[0].split(':'); N=1+len(x[3].split(',')) if len(x)>3 else 1; k=max(1,min(m,cap//(W*N))); oo={1:TTC(k*W)}
        if N>1: oo[N]=TTC(k*W*N)
        C=[]; Us=[]
        for s in range(0,m,k): y=Q[s:s+k]; n=len(y); y=torch.cat((y,y[:1].expand(k-n,-1,-1))); c,u=srch6(oo,y,p,a); C.append(c[:,:n]); Us.append(u[:n].cpu())
        del oo; torch.cuda.empty_cache(); C=torch.cat(C,1); res[a]=dict(C=C,U=torch.cat(Us)); torch.save(res,out+'.pt'); print(f'{a:28s} settled rms '+' '.join(f'{x:.2f}' for x in (C.mean((1,2)).sqrt()*100).tolist())+' | median window '+' '.join(f'{x:.2f}' for x in (C.flatten(1).median(1).values.sqrt()*100).tolist())+f'  s {time.time()-t0:.0f}',flush=True)
    print('JOB_OK')
