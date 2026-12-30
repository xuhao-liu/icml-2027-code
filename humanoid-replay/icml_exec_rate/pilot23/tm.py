"""simulator time per control step against the number of robots"""
import os,sys,time; P_='/data/private/user8/opensource/icml_exec_rate/'; sys.path[:0]=[P_+'pilot20',P_+'pilot10']; from rj import *
Q=fresh(96,1,1000); 
for n in (32,64,128,256,512,1024,2048,4096,8192):
    o=TTC(n); mid=torch.zeros(n,dtype=torch.long,device=D); U=torch.zeros(n,3,35,device=D); t0=mid+100; cmd,ref=o.window(Q,mid,t0,20+LA,U); o.run(cmd,ref,20); torch.cuda.synchronize(); t=time.time(); o.run(cmd,ref,20); torch.cuda.synchronize(); print(n,f'ms per control step {1e3*(time.time()-t)/20:.1f}',flush=True); del o; torch.cuda.empty_cache()
print('JOB_OK')
