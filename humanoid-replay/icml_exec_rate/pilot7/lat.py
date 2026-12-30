"""wall time for ONE motion with exactly the worlds an arm needs, interleaved. usage: lat.py T"""
import sys; from ttc2 import *
T=int(sys.argv[1]); Q=real(1,1000); Q=torch.cat([Q]*(T//1000+1),1)[:,:T]; W=len(range(0,T-1,20))
def tim(o,H,reps=3):
    mid=torch.zeros(o.n,dtype=torch.long,device=D); U=torch.zeros(o.n,H//KN+2,35,device=D); r=[]
    for _ in range(reps+1): torch.cuda.synchronize(); a=time.time(); cmd,ref=o.window(Q,mid,mid,H+LA,U); o.run(cmd,ref,H,keep=20); torch.cuda.synchronize(); r.append((time.time()-a)/H*1000)
    return np.median(r[1:])
for rnd in range(2):
    for n in (1,80,320,1024,2000,4000,W*40):
        o=TTC(n); print('worlds',n,'ms per simulated control step',round(tim(o,40),2),flush=True); del o; torch.cuda.empty_cache()
print('JOB_OK')
