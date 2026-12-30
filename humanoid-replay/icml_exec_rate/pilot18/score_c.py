import json,numpy as np
c=json.load(open('chk.json')); p=np.array(json.load(open('../pilot17/n.json'))['par8_40_bake0.5']['glob']); r=np.random.default_rng(0)
for k,v in c.items(): x=np.array(v['glob']); b=[(lambda i:p[i].mean()/x[i].mean())(r.integers(0,24,24)) for _ in range(4000)]; print(k,x.mean().round(2),'P/this',(p.mean()/x.mean()).round(2),np.quantile(b,[.025,.975]).round(2),'better on',(p<x).sum())
