"""G1 Moves (61 motion-capture clips retargeted to the G1, already at 50 fps, breadth-first joint order) -> g1m.npz in the format of the other sources. Only reads the references, runs no tracker."""
import numpy as np,json,os
R='/data/private/user8/opensource/mimic/data/motion_pools_v1/g1moves/'; O='/home/user8/borderline_run_storage/lafan_g1_20261227/'; I=[json.loads(l) for l in open(R+'index.jsonl')]; Q=[];n=[];name=[];cat=[];sp=[]
V=np.load('/home/user8/borderline_run_storage/rejoin_learn_20261222/env.npz')['inv']; M_=[0,3,6,9,13,17,1,4,7,10,14,18,2,5,8,11,15,19,21,23,25,27,12,16,20,22,24,26,28]; assert V.tolist()==M_,V.tolist() # the references store the breadth-first joint order of Isaac Lab
rd=lambda f:np.loadtxt(f,delimiter=',',skiprows=1)
for r in sorted(I,key=lambda r:r['motion_id']):
    d=r['reference_dir']+'/'; p,w,j=rd(d+'body_pos.csv'),rd(d+'body_quat.csv'),rd(d+'joint_pos.csv')[:,M_]; q=np.concatenate((p,w/np.linalg.norm(w,axis=1,keepdims=True),j),1).astype('f'); assert q.shape[1]==36; Q.append(q); n.append(len(q)); name.append(r['motion_id']); cat.append(r['subset']); sp.append(np.abs(np.diff(j,axis=0)).max()*50)
q=np.concatenate(Q); np.savez(O+'g1m.npz',q=q,n=np.array(n),name=np.array(name),cat=np.array(cat),speed=np.array(sp)); print(len(n),'clips',q.shape,'pelvis height',q[:,2].min().round(2),q[:,2].max().round(2))
z=np.load(O+'lafA.npz')['q']; print('joint means here ',' '.join(f'{v:5.2f}' for v in q[:,7:].mean(0))); print('joint means LAFAN',' '.join(f'{v:5.2f}' for v in z[:,7:].mean(0))); print('joint sd here ',' '.join(f'{v:5.2f}' for v in q[:,7:].std(0))); print('joint sd LAFAN',' '.join(f'{v:5.2f}' for v in z[:,7:].std(0)))
for T in (800,1000,1200,1500):
    ok=[i for i in range(len(n)) if n[i]>=T+5]; s=np.cumsum(n)-np.array(n); t=[i for i in ok if np.abs(2*(q[s[i]:s[i]+T,3]*q[s[i]:s[i]+T,5]-q[s[i]:s[i]+T,4]*q[s[i]:s[i]+T,6])).max()<np.sin(np.pi/3)]; print(T,'long enough',len(ok),'tilt below 60',len(t),'of these joint speed below 60/50/40',[sum(sp[i]<v for i in t) for v in (60,50,40)],{c:sum(cat[i]==c for i in t) for c in set(cat)})
