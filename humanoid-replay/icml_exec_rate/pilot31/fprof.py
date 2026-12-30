import sys; A=sys.argv; sys.argv=['x']; from edit import *; sys.argv=A
import time
n=int(A[1]); o=TTC(n); e=o.e; Q=other(os.environ['SRC'],0,1,500); mid=torch.zeros(n,dtype=torch.long); U=torch.zeros(n,56,35)
R=sim(o,Q,mid,U,.8,.3,0); 
def T(f,k=200):
    f(); t=time.perf_counter()
    for _ in range(k): f()
    return round((time.perf_counter()-t)/k*1e3,3)
e.sense(); ob=e.base(); a=e.net(ob,e.C); w=getattr(e.net,'w',None)
print('sense',T(e.sense),'base',T(e.base),'net',T(lambda:e.net(ob,e.C)),'phys',T(lambda:e.physics(a*0)))
if hasattr(e.net,'T'):
    x=ob; T0=e.net.T; sil=torch.nn.functional.silu
    print('embed',T(lambda:sil(x@T0['obs_embed.0'])@T0['obs_embed.2']),{k:tuple(v.shape) for k,v in T0.items()},'expert shapes',tuple(e.net.half.shape),tuple(e.net.down.shape),'idx',len(e.net.idx),{k:tuple(v.shape) for k,v in w.items() if 'MatMul' in k})

if hasattr(e.net,'lib'):
    B=type(e.net).__mro__[1]; C1={k:v.clone() for k,v in e.C.items()}; C2={k:v.clone() for k,v in e.C.items()}; d=0
    for _ in range(40): x=ob+.3*torch.randn_like(ob); d=max(d,float((e.net(x,C1)-B.forward(e.net,x,C2)).abs().max()))
    print('max difference C against torch',d,'size',float(a.abs().mean()),{k:float((C1[k]-C2[k]).abs().max()) for k in C1})
