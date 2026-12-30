"""bbob_fit.py PART NPARTS DIM INST0 NINST OUT : after the test. Repeats every fit of bbob/run3.py with the same random numbers, then
(1) checks R2 on fresh isotropic samples, (2) records whether the fitted quadratic is convex along the proposal,
(3) measures best-of-N on the FITTED QUADRATIC itself (2^18 draws), which separates the error of the law from the error of the fit."""
import sys,os
P=os.path.dirname(os.path.abspath(__file__)); s=open(P+'/../bbob/run3.py').read()
def r(a,b):
    global s
    assert s.count(a)==1,a; s=s.replace(a,b)
r("own=f(x0+sg*r.standard_normal((m,n))@A.T)","zo=r.standard_normal((m,n)); own=f(x0+sg*zo@A.T); ho=(1-((own-feat(zo)@c)**2).mean()/own.var()) if sn=='iso' else ho")
r("T=np.concatenate([f(x0+sg*r.standard_normal((2**16,n))@A.T) for _ in range(4)]); mean=T.mean(); T=emin(T,J)","T=np.concatenate([c[0]+z@gg+.5*(z*z)@hh for z in (r.standard_normal((2**16,n)) for _ in range(4))]); mean=T.mean(); T=emin(T,J)")
r("(f0,r2,mean,yt.min(),nw,own.min(),*T,","(f0,r2,mean,ho,hh.min(),hh.max(),*T,")
exec(compile(s,'bbob_fit','exec'))
