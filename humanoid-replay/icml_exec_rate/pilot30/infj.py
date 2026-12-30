"""the joint editor of the paper with one change: the error trajectory of a window is replaced by its part along the leading nd error directions of the response.
mode ex: exact projection (what noise-free scores could tell at best). mode fd: projection estimated from the scores of 2*nd probes of the size of the damped step, simulator steps counted. offsets at window borders and the size of the step stay known, gifts to the rival."""
import inspect,rj
from rj import *
src=inspect.getsource(rj.srch7); a='HH,gg=asm(A,E,w1.h,W,G)'; assert src.count(a)==1
src=src.replace('def srch7(os_,','def srchj(oN,nd,mode,os_,').replace(a,'HH,gg=asm(A,prb(w1,wN,U,S0,A,E,nd,mode),w1.h,W,G)').replace("w1=Win(os_[0],Q,1);","w1=Win(os_[0],Q,1); wN=Win(oN,Q,2*nd) if mode=='fd' else None;")
assert src.count('wN=Win')==1
LG=[]
def prb(w1,wN,U,S0,A,e,nd,mode,LAM=3e-4):
    B=A[:,105:245]; n=len(B); ar=torch.arange(n,device=D); l,V=torch.linalg.eigh(B@B.transpose(1,2)); l=l.flip(1).clamp(min=1e-12); V=V.flip(2); g=(V.transpose(1,2)@(B@e[:,:,None]))[:,:,0]; gh=g[:,:nd]
    if mode=='fd':
        r=(g[:,:8]/(l[:,:8]+LAM)).norm(dim=1)[:,None].clamp(min=1e-3); pr=torch.cat((V[:,:,:nd].transpose(1,2),-V[:,:,:nd].transpose(1,2)),1)*r[:,None]
        z=rotxy(torch.cat((torch.zeros(n,2*nd,35,device=D),pr),2).view(n,2*nd,w1.k,35),w1.h,True)*SC_; wN.S=sub(S0,ar.repeat_interleave(2*nd)); _,Ep=runx(wN,U,z); sc=torch.nan_to_num((Ep*WV.sqrt()).square().sum(2),nan=1.,posinf=1.).clamp(max=1.); gh=(sc[:,:nd]-sc[:,nd:])/(4*r)
    x=(B.transpose(1,2)@(V[:,:,:nd]@(gh/l[:,:nd])[:,:,None]))[:,:,0]
    LG.append((float((x-e).square().sum()/e.square().sum()),float((gh-g[:,:nd]).square().sum()/g[:,:nd].square().sum()))); return x
ns=dict(vars(rj)); ns.update(prb=prb); exec(src,ns); srchj=ns['srchj']
