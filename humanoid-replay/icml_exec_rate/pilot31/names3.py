"""order of the motions of htc.npz in all runs (the fixed shuffle of dim_src.other, seed 11, T=1500) -> names3.json; checks against every motion used before"""
import numpy as np,json
L='/home/user8/borderline_run_storage/lafan_g1_20261227/'; z=np.load(L+'htc.npz',allow_pickle=True); n=z['n']; s=np.cumsum(n)-n; q=z['q']; T=1500
O=np.array([i for i in np.flatnonzero(n>=T+5) if np.abs(2*(q[s[i]:s[i]+T,3]*q[s[i]:s[i]+T,5]-q[s[i]:s[i]+T,4]*q[s[i]:s[i]+T,6])).max()<np.sin(np.pi/3)]); np.random.default_rng(11).shuffle(O); assert len(O)==60
h=np.load('/home/user8/borderline_run_storage/rejoin_learn_20261222/ht640.npz',allow_pickle=True); b=np.load(L+'htb.npz',allow_pickle=True); me=set(int(i) for i in z['idx']); print('overlap with ht640',len(me&set(int(i) for i in h['idx'])),'with the second test',len({(k,int(i)) for k,i in zip(z['kind'],z['idx'])}&{(k,int(i)) for k,i in zip(b['kind'],b['idx'])}))
json.dump(dict(name=[str(z['name'][i]) for i in O],kind=[str(z['kind'][i]) for i in O],order=O.tolist()),open('names3.json','w')); print({k:[str(z['kind'][i]) for i in O].count(k) for k in ('Interaction','Daily')}); print('JOB_OK')
