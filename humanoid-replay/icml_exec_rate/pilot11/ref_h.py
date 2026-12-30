"""original Humanoid-GPT loop on CPU for three clips: saves constants, references, observations and executed motion, to check the GPU port"""
import sys,numpy as np; H='/data/private/user8/opensource/mimic/third_party/Humanoid-GPT'; sys.path.insert(0,H)
import mujoco
from jax import tree_util as jtu
from tracking.convert_qpos2kpt import qpos2kpt
from tracking.infer_utils import G1TrackInferFn,G1TrackMjSim,apply_ema_qpos,g1_infer_env_config
from tracking.policy import Args,get_policy_onnx
from tracking import constants as c
z=np.load('/home/user8/borderline_run_storage/rejoin_learn_20261222/train.npz'); n=z['n']; s=np.cumsum(n)-n; q=z['q']; O=np.flatnonzero(n>=605); np.random.default_rng(3).shuffle(O)
cfg=g1_infer_env_config(ctrl_dt=.02); m=mujoco.MjModel.from_xml_path(str(c.TRACK_XML)); P=get_policy_onnx(Args(policy_type='mlp',device='cpu',onnx_track=H+'/storage/ckpts/pns_wo_priv216.onnx')); out=dict(kp=c.KPs,kd=c.KDs,act_scale=c.ACTION_SCALE*cfg.action_scale,torque=c.TORQUE_LIMIT,default=c.DEFAULT_QPOS[7:],names=np.array(c.ACTION_JOINT_NAMES))
for k in range(3):
    x=apply_ema_qpos(q[s[O[k]]:s[O[k]]+600].astype(np.float64)); r=qpos2kpt(m,qpos_src=x,freq_src=50.,freq_tgt=50,interp_sec=0.,end_default_sec=0.,debug=False,foot_contact_est=False,height_clip_mode=None,video_path=None); q0=r['qpos'][0].copy(); sim=G1TrackMjSim(init_qpos=q0,headless=True,ctrl_dt=cfg.ctrl_dt); f=G1TrackInferFn(cfg,sim.mj_model,P,privileged=False); st=sim.reset(sim.init_state()); st.mj_data.qpos[:]=q0; st.mj_data.qvel[:]=r['qvel'][0]; mujoco.mj_forward(sim.mj_model,st.mj_data); keep=[]; get=f.get_nn_state; f.get_nn_state=lambda *a:(keep.append(get(*a)) or keep[-1]); X=[];V=[];A=[]
    for t in range(599):
        X.append(st.mj_data.qpos.copy()); V.append(st.mj_data.qvel.copy()); g=lambda i:jtu.tree_map(lambda a:a[i][None],r); a=f.infer_onnx(st,dict(ref_curr=g(t),ref_next=g(t+1))); A.append(f.info['nn_action'][0].copy()); st=sim.step(st,a)
    out.update({f'ref{k}':r['qpos'],f'obs{k}':np.concatenate(keep),f'x{k}':np.array(X),f'v{k}':np.array(V),f'a{k}':np.array(A)}); print(k,'root xy error cm',100*np.linalg.norm(np.array(X)[:,:2]-r['qpos'][:599,:2],axis=1).mean(),flush=True)
np.savez('/data/private/user8/opensource/icml_exec_rate/pilot11/ref_h.npz',**out)
g=P.onnx_model; print('ok')