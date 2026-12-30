"""proposal covariance from the pooled gradient second moment G and mean Hessian H of training windows.
One pass keeps Ne of N draws of N(0,S). Expected drop of the cost for a window with gradient g (elite mean = -kap S g/sqrt(V) + N(0,S/Ne)), V = g'Sg + psi/2 tr((HS)^2) + nu:
   kap g'Sg/sqrt(V) - kap^2/2 g'SHSg/V - tr(HS)/(2Ne)
In the common basis of (G,H) this is a problem over the diagonal s>=0; its optimum gives zero noise to directions whose gain G/H is under a common level."""
import torch,numpy as np
from statistics import NormalDist
def kappa(N,Ne):
    f=NormalDist(); return float(np.mean(np.sort(np.random.default_rng(0).standard_normal((20000,N)),1)[:,-Ne:]))
def load(files):
    R=[torch.load(f,weights_only=False) for f in files]; n=sum(r['nw'] for r in R); return {k:sum(r[k]*r['nw'] for r in R)/n for k in ('Ga','He')},sum(np.array(r['stat'])*r['nw'] for r in R)/n
def basis(G,H,floor=.03):
    """x = B a with B'HB = I and B'GB = diag(lam)"""
    k=slice(35,175); G=(G+G.T)[k,k]/2; H=(H+H.T)[k,k]/2; l,V=torch.linalg.eigh(H); l=l.clamp(min=floor*float(l.max())); W=V/l.sqrt(); g,Q=torch.linalg.eigh(W.T@G@W); return g.flip(0).clamp(min=0),(W@Q).flip(1)
def gain(s,lam,kap,Ne,psi,nu):
    a=(lam*s).sum(); V=a+psi/2*(s*s).sum()+nu; return kap*a/V.sqrt()-kap**2/2*(lam*s*s).sum()/V-s.sum()/(2*Ne)
def design(lam,N,Ne,psi,nu=0.,steps=4000):
    kap=kappa(N,Ne); u=(lam/lam.max()).sqrt().clone().clamp(min=1e-3)*float(lam.max())**.5*.3; u.requires_grad_(True); o=torch.optim.Adam([u],lr=float(u.max())*.02)
    for i in range(steps): f=-gain(u*u,lam,kap,Ne,psi,nu); o.zero_grad(); f.backward(); o.step()
    s=(u*u).detach(); s[s<1e-4*s.max()]=0.; return s,float(-f)
def full(B,s): S=torch.zeros(175,175,dtype=torch.double); S[35:,35:]=(B*s)@B.T; return S
if __name__=='__main__':
    import sys; R,st=load(sys.argv[1:]); lam,B=basis(R['Ga'],R['He']); H=R['He'][35:,35:]; H=(H+H.T)/2; q=st[1]-st[2]; psi=q/(.5*float((H@H).sum())); print(f'cost {st[0]*1e4:.1f} cm^2 linear share {st[2]/st[1]:.2f} psi {psi:.1f}'); G=R['Ga'][35:,35:]
    print('lam (cm^2)',' '.join(f'{x*1e4:.2f}' for x in lam[:24].tolist()))
    for N,Ne in ((40,9),(20,5),(10,3)):
        kap=kappa(N,Ne); s,f=design(lam,N,Ne,psi); a=float(torch.trace(G)); V=a+q; g0=kap*a/V**.5-kap**2/2*float(torch.trace(G@H))/V-float(torch.trace(H))/(2*Ne); best=max((kap*a*c/(a*c+q*c*c)**.5-kap**2/2*float(torch.trace(G@H))*c*c/(a*c+q*c*c)-c*float(torch.trace(H))/(2*Ne),c) for c in np.geomspace(.05,20,60)); print(f'N {N} Ne {Ne}: predicted drop per pass (cm^2) default {g0*1e4:.2f}, best rescaled default {best[0]*1e4:.2f} at scale^2 {best[1]:.2f}, designed {f*1e4:.2f}, active directions {(s>0).sum()} spread^2',' '.join(f'{x:.3g}' for x in (s/s.max())[:16].tolist())) 
