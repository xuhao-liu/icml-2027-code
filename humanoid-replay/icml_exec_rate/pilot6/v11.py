"""read the 3072 existing HY-Motion references (50 steps, fp32) into one array"""
import json,numpy as np
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
from borderline.io import load_ref
R=Path('/data/private/user8/opensource/borderline/data/runs/confirm/confirm_v11_20261029/full/g1/references')
def f(p): a,b,c=load_ref(p); return np.concatenate((a,b,c),1).astype('f')
if __name__=='__main__':
    P=sorted(R.iterdir())
    with ProcessPoolExecutor(32) as e: Q=list(e.map(f,P,chunksize=16))
    n=min(map(len,Q)); print(len(Q),'lengths',sorted({len(q) for q in Q})); np.savez('/data/private/user8/opensource/icml_exec_rate/pilot6/v11.npz',Q=np.stack([q[:n] for q in Q])[None],names=np.array(['full']),jobs=np.array([[int(p.name.split('_')[1])-20001,int(p.name[-3:])] for p in P])); print('JOB_OK')
