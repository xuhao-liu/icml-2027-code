"""results of the second blind test from data/b2.json"""
import json,re,numpy as np
D=json.load(open('data/b2.json')); G=lambda v:float(np.exp(np.mean(np.log(np.array(v)))))
def nm(k):
    for a,b in (('6 1 1','ours7'),('9 1 2','ours20'),('24 1 2','ours50'),('49 1 2','ours100'),('19 1 1','ours20s'),('49 1 1','ours50s'),('3 3 2','v1_20'),('8 3 4','v1_100'),('none','none')):
        if k.startswith(a): return b
    m=re.match(r'cem (\d+) 40',k)
    if m: return 'cem'+m.group(1)
    for a,b in (('icem:16','win80'),('icem:8','win40'),('icem:4','win18'),('seq:4','ttco'),('seq:8','ttco8')):
        if a in k: return b
    if k.startswith('ilc'): return 'ilc '+k.split()[-1]
    return k
def load(x):
    R={}
    for f,p in ((f'H{x}',''),(f'Hws{x}',''),(f'Hcm{x}','const '),(f'Hilc{x}',''),(f'Hbig{x}',''),(f'Hs201{x}','s201 '),(f'Hs202{x}','s202 '),(f'X{x}',''),(f'Xws{x}',''),(f'Hcpu{x}','cpu ')):
        for k,v in D.get(f,{}).items(): R[p+nm(k)]=dict(g=np.array(v['g']),l=np.array(v['l']),f=np.array(v['f']),s=v['s']/(60*75),t=v['t'])
    for k,s in dict(ttco=13140,ttco8=51540,win18=3380,win40=13380,win80=51940).items():
        if k in R: R[k]['s']=s
    return R
R={x:load(x) for x in ('','_h')}; rg=np.random.default_rng(0); B=rg.integers(0,60,(4000,60))
def ratio(x,a,b,q='g'):
    r=R[x]; A=r[a] if isinstance(a,str) else a; C=r[b] if isinstance(b,str) else b; d=np.log(np.array(A[q])/np.array(C[q])); bs=d[B].mean(1); return float(np.exp(d.mean())),float(np.exp(np.quantile(bs,.05))),float(np.exp(np.quantile(bs,.95)))
if __name__=='__main__':
    for x in R:
        print('tracker',x or 'holo')
        for k,v in sorted(R[x].items(),key=lambda a:-G(a[1]['g'])): print(f"{k:16s} {v['s']:7.0f} | {G(v['g']):6.2f} | {G(v['l']):5.2f} | {100*v['f'].mean():5.1f}")
