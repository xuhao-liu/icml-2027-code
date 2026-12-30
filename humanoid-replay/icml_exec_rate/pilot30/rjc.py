"""check of one convention in the joint editor (rj.srch7). In the training data (jd.errs) the horizontal error of a window is measured as if the window started on the COMMAND; in the editor (Win.run, runx) windows restart on the DESIRED motion.
old: the editor of the paper, unchanged.   fix: windows restart on the desired motion, response and offset formula adapted (start knot subtracted, no U terms).   cst: windows restart on the command, formulas unchanged."""
import inspect,rj
from rj import *
src=inspect.getsource(rj.srch7); dsr=inspect.getsource(rj.drift)
def shifted(A): B=A.clone(); q=WV.sqrt(); B[:,70,0::3]-=SC_[0]*q[0::3]; B[:,71,1::3]-=SC_[1]*q[1::3]; return B # knots b-2..b+5, start knot = entries 70.., heading frame; error rows are (sample, point, axis)
a='HH,gg=asm(A,E,w1.h,W,G)'; assert src.count(a)==1
r1="r=d-U[:,2*torch.arange(W,device=D),:2]; P=U[:,:1,:2]+r.cumsum(1)"; r2="RP[:,:,0,0]+=sc; RP[:,:,1,1]+=sc; "; assert dsr.count(r1)==1 and dsr.count(r2)==1
S={}
ns=dict(vars(rj)); exec(src,ns); S['org']=ns['srch7']
nf=dict(vars(rj)); nf['shifted']=shifted; exec(dsr.replace(r1,"P=d.cumsum(1)").replace(r2,""),nf); exec(src.replace(a,'HH,gg=asm(shifted(A),E,w1.h,W,G)'),nf); S['fix']=nf['srch7']
import gn,cov
k="S['qp'][s.left,:2]=ref[:,0,:2]"; wsrc=inspect.getsource(cov.Win); rsrc=inspect.getsource(gn.runx); assert wsrc.count(k)==1 and rsrc.count(k)==1
nw=dict(vars(cov)); exec(wsrc.replace(k,k.replace('ref[','cmd[')),nw); ng=dict(vars(gn)); exec(rsrc.replace(k,k.replace('ref[','cmd[')),ng)
nc=dict(vars(rj)); nc['Win']=nw['Win']; nc['runx']=ng['runx']; exec(src,nc); S['cst']=nc['srch7']
