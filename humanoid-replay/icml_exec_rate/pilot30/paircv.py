import json,numpy as np
for f in ('cvm','cvh'):
    R=json.load(open(f+'.json')); ks=list(R); fb=[k.split('~')[1] for k in ks if not k.endswith('~0/0')][0]; r=np.random.default_rng(0)
    for pre in ('','ref@'):
        for z in (fb,'0/0'):
            a=pre+'org:4,.2~'+z
            if a not in R: continue
            for k in ks:
                if k.startswith(pre+'org') or not k.endswith('~'+z) or (pre=='' and k.startswith('ref@')) or (pre and not k.startswith(pre)): continue
                d=np.log(R[k]['glob'])-np.log(R[a]['glob']); b=[d[r.integers(0,len(d),len(d))].mean() for _ in range(4000)]; df=100*(np.array(R[k]['fall'])-np.array(R[a]['fall'])); print(f,k,'ratio to org %.3f [%.3f,%.3f]'%(np.exp(d.mean()),*np.exp(np.quantile(b,(.05,.95)))),'falls %+.1f'%df.mean(),'better on %d/%d'%((d<0).sum(),len(d)))
