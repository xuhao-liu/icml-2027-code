"""explained share of old and new response networks on the held-out files of the new data. usage: ev2.py shard net ..."""
import sys; A=sys.argv; sys.argv=['x']; from core2 import *; sys.argv=A
cx,e0,f,e,fid,rd=torch.load(A[1]); te=((fid%1000)%20==7).nonzero()[:,0][:8000]; WS=SQ
def pel(d): return (d.view(*d.shape[:-1],10,14,3)/WS)[...,4,:,:2].mean(-2)
def shp(d): x=d.view(*d.shape[:-1],10,14,3)/WS; x=x.clone(); x[...,:2]-=x[...,:2].mean(-2,keepdim=True); return (x*WS).flatten(-3)
for nm in A[2:]:
    n2=load2(nm) if os.path.basename(nm)[:2]=='r2' else None; rp=None if n2 else JR(nm); T=torch.zeros(3,6,device=D)
    with torch.no_grad():
        for i in te.split(400):
            x,y=f[i].to(D).float(),e[i].to(D).float()/10; x=x-x.mean(1,keepdim=True); y=y-y.mean(1,keepdim=True); c=cx[i].to(D).float(); A_=n2(torch.cat((c,e0[i].to(D).float()),1))/10 if n2 else rp(c); d=y-x@A_; q=lambda v:v.square().sum((1,2)); T.index_add_(0,(fid[i]//10**6).to(D),torch.stack((q(d),q(y),q(pel(d)),q(pel(y)),q(shp(d)),q(shp(y))),1))
    print(f'{nm:28s} explained all/pelvis/shape: '+' | '.join('AHL'[k]+' '+'/'.join(f'{float(1-T[k,2*j]/T[k,2*j+1]):.3f}' for j in range(3)) for k in range(3)),flush=True)
