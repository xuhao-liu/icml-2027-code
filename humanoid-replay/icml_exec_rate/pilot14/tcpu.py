"""CPU MuJoCo time for one 20 ms control step of R copies (20 physics steps, PD torque every 4)"""
import time,numpy as np,mujoco as mj,sys
from mujoco import rollout
XML='/data/private/user8/opensource/mimic/third_party/Humanoid-GPT/storage/assets/unitree_g1_5010/scene_mjx_track.xml'; O='/home/user8/borderline_run_storage/rejoin_learn_20261222/'
m=mj.MjModel.from_xml_path(XML); m.opt.timestep=.001; z=np.load(O+'env.npz'); kp,kd=z['kp'],z['kd']; print('nq',m.nq,'nu',m.nu,'solver',m.opt.solver,'iter',m.opt.iterations,m.opt.ls_iterations,'integrator',m.opt.integrator,'cone',m.opt.cone)
q=np.load(O+'ht640.npz')['q'][:200]
for R in (1,8,16):
    for nt in sorted({1,min(R,8),R}):
        ro=rollout.Rollout(nthread=nt); ds=[mj.MjData(m) for _ in range(nt)]; st=mj.mjtState.mjSTATE_FULLPHYSICS; ns=mj.mj_stateSize(m,st); S=np.zeros((R,ns)); d=ds[0]
        for i in range(R): d.qpos[:]=q[i*3]; d.qvel[:]=0; mj.mj_getState(m,d,S[i],st)
        w=np.zeros((R,m.nv)); T=[]
        for k in range(150):
            t=time.perf_counter()
            for _ in range(5):
                Q=S[:,1:1+m.nq]; V=S[:,1+m.nq:1+m.nq+m.nv]; u=kp*(q[0,7:]-Q[:,7:])-kd*V[:,6:]; c=np.repeat(u[:,None],4,1); X,_=ro.rollout(m,ds,S,control=c,initial_warmstart=w); S=X[:,-1].copy(); w=np.stack([ds[0].qacc_warmstart]*R)
            T.append(time.perf_counter()-t)
        print(f'copies {R} threads {nt}: {1e3*np.median(T[20:]):.2f} ms per control step (p90 {1e3*np.quantile(T[20:],.9):.2f}), height {S[:,3].mean():.2f}',flush=True); ro.close()