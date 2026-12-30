import mujoco as mj,numpy as np,time,sys
from mujoco import rollout
m=mj.MjModel.from_xml_path('/data/private/user8/opensource/mimic/third_party/Humanoid-GPT/storage/assets/unitree_g1_5010/scene_mjx_track.xml'); m.opt.timestep=.001; N=8; d=[mj.MjData(m) for _ in range(N)]; p=rollout.Rollout(nthread=N); n=6
x=np.zeros((n,72)); x[:,3]=.78; x[:,4]=1; w=np.zeros((n,35)); u=np.zeros((n,4,29))
for ns,cs in ((4,None),(4,1),(20,1)):
    u=np.zeros((n,ns,29)); t=time.time()
    for _ in range(200): p.rollout(m,d,x,u,initial_warmstart=w,chunk_size=cs)
    print(ns,cs,'ms per call',(time.time()-t)*5)
dd=mj.MjData(m); dd.qpos[:]=x[0,1:37]; t=time.time()
for _ in range(1000): mj.mj_step(m,dd)
print('one step ms',time.time()-t)
