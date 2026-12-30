"""draws the motions of the second frozen test from htn.npz: fixed seed, at most one motion per group of near copies, all HighlyDynamic, the rest half Interaction, half Daily. Kinematics only."""
import numpy as np,json
L='/home/user8/borderline_run_storage/lafan_g1_20261227/'; z=np.load(L+'htn.npz',allow_pickle=True); n,q,cat,gr,idx=z['n'],z['q'],z['cat'],z['group'],z['idx']; s=np.cumsum(n)-n
rg=np.random.default_rng(2028); o=rg.permutation(len(n)); seen=set(); take=[]
for c,k in (('HighlyDynamic',2),('Interaction',29),('Daily',29)):
    m=0
    for i in o:
        if cat[i]==c and gr[i] not in seen and m<k: take.append(i); seen.add(gr[i]); m+=1
    print(c,m)
np.savez(L+'htb.npz',q=np.concatenate([q[s[i]:s[i]+n[i]] for i in take]),n=n[take],idx=idx[take],kind=cat[take],name=np.array([f'{cat[i]}_{idx[i]}' for i in take]))
sp=[float(np.linalg.norm(np.diff(q[s[i]:s[i]+1500:50,:2],axis=0),axis=1).mean()) for i in take]; print('motions',len(take),'speed m/s',np.quantile(sp,[.1,.5,.9]).round(2),'min height of the pelvis',round(min(float(q[s[i]:s[i]+1500,2].min()) for i in take),2)); print('JOB_OK')
