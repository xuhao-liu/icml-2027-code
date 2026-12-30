"""training pool: segments of 8 s from clips that no test has used. Excluded: every clip of 60 s or longer (the 60 s test pool) and numbers 0-119 of the shuffled 20 s list"""
import sys; sys.path[:0]=['/data/private/user8/opensource/icml_exec_rate/pilot10']; import numpy as np
L='/home/user8/borderline_run_storage/rejoin_learn_20261222/'
def pool(T=400):
    z=np.load(L+'train.npz'); n=z['n']; s=np.cumsum(n)-n; q=z['q']; ok=lambda x:np.abs(2*(x[:,3]*x[:,5]-x[:,4]*x[:,6])).max()<np.sin(np.pi/3)
    A=np.array([i for i in np.flatnonzero(n>=1005) if ok(q[s[i]:s[i]+1000])]); np.random.default_rng(7).shuffle(A); ex=set(A[:120].tolist())|set(np.flatnonzero(n>=3005).tolist()); O=[]
    for i in np.flatnonzero(n>=T+5):
        if i in ex: continue
        for k in range((n[i]-5)//T):
            x=q[s[i]+k*T:s[i]+(k+1)*T]
            if ok(x): O.append((i,k))
    O=np.array(O); np.random.default_rng(19).shuffle(O); return O,A,z
if __name__=='__main__':
    O,A,z=pool(); n=z['n']; print('clips',len(n),'hours',n.sum()/50/3600,'segments of 8 s',len(O),'from',len(set(O[:,0].tolist())),'clips; excluded long',(n>=3005).sum(),'keys',list(z.keys())); 
    for k in z.keys():
        if k not in ('q','n'): print(k,z[k].shape,z[k].dtype,z[k][:3])
