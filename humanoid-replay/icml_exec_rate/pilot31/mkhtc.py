"""draws the motions of the third frozen test from htn.npz: groups that the second test (htb.npz) did not use, one motion per group, 29 Interaction (all groups that are left), 31 Daily. Kinematics only."""
import numpy as np
L='/home/user8/borderline_run_storage/lafan_g1_20261227/'; z=np.load(L+'htn.npz',allow_pickle=True); n,q,cat,gr,idx=z['n'],z['q'],z['cat'],z['group'],z['idx']; s=np.cumsum(n)-n
b=np.load(L+'htb.npz',allow_pickle=True); used={(c,int(i)) for c,i in zip(b['kind'],b['idx'])}; seen={gr[i] for i in range(len(n)) if (cat[i],int(idx[i])) in used}; assert len(used)==60 and len(seen)==60
o=np.random.default_rng(2030).permutation(len(n)); take=[]
for c,k in (('Interaction',29),('Daily',31)):
    m=0
    for i in o:
        if cat[i]==c and gr[i] not in seen and m<k: take.append(i); seen.add(gr[i]); m+=1
    print(c,m)
assert len(take)==60 and not used&{(cat[i],int(idx[i])) for i in take}
np.savez(L+'htc.npz',q=np.concatenate([q[s[i]:s[i]+n[i]] for i in take]),n=n[take],idx=idx[take],kind=cat[take],name=np.array([f'{cat[i]}_{idx[i]}' for i in take]))
print('motions',len(take),'min height of the pelvis',round(min(float(q[s[i]:s[i]+1500,2].min()) for i in take),2)); print('JOB_OK')