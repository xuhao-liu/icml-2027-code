import json,re,sys,numpy as np
z=np.load('/home/user8/borderline_run_storage/lafan_g1_20261227/lafB.npz'); n=z['n']; s0=np.cumsum(n)-n; q=z['q']; T=1500; O=np.array([i for i in np.flatnonzero(n>=T+5) if np.abs(2*(q[s0[i]:s0[i]+T,3]*q[s0[i]:s0[i]+T,5]-q[s0[i]:s0[i]+T,4]*q[s0[i]:s0[i]+T,6])).max()<np.sin(np.pi/3)]); np.random.default_rng(11).shuffle(O); nm=z['name']; f_=lambda O:np.array([re.sub(r'[#:_/]*\d+$','',str(x)) for x in nm[O]]) if len(set(nm[O]))==len(O) else np.array([str(x) for x in nm[O]])
print('C2 files',len(set(f_(O[:40]))),'S files',len(set(f_(O[40:56]))),'next16 files',len(set(f_(O[56:72]))),'overlap S/C2',len(set(f_(O[:40]))&set(f_(O[40:56]))),'overlap next/C2|S',len(set(f_(O[56:72]))&set(f_(O[:56]))),'all test files',len(set(f_(O))),'names',nm[O[:3]])
fl=f_(O[:40]); U,g=np.unique(fl,return_inverse=True); r=np.random.default_rng(0); G=[np.flatnonzero(g==i) for i in range(len(U))]; IX=[np.concatenate([G[i][r.integers(0,len(G[i]),len(G[i]))] for i in r.integers(0,len(U),len(U))]) for _ in range(5000)]
for f,fb in (('../pilot29/C2.json','0.8/0.3'),('../pilot29/C2h.json','0.25/0')):
    R={k[:-len('~'+fb)]:v for k,v in json.load(open(f)).items() if k.endswith('~'+fb)}; o=next(k for k in R if k.startswith('ref@30')); a=np.array(R[o]['fall']); print(f,'ours falls',100*a.mean())
    for k,v in R.items():
        if k==o: continue
        b=np.array(v['fall']); d=100*(a-b); e=np.log(np.array(R[o]['glob']))-np.log(np.array(v['glob'])); print(f'  {k:24s} falls {100*b.mean():.2f} difference {d.mean():+.2f} [{np.quantile([d[i].mean() for i in IX],.05):+.2f},{np.quantile([d[i].mean() for i in IX],.95):+.2f}] | global ratio {np.exp(e.mean()):.3f}')
