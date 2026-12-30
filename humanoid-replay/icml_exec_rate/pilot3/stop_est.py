import json,numpy as np
D='/data/private/user8/opensource/icml_exec_rate/pilot3/'
for name in ('v2','sonic'):
    R=[json.loads(l) for l in open(D+f'A_{name}.jsonl')]; X=[];F=[]
    for r in R:
        if 'seg' not in r: continue
        f=np.array(r['floor'])
        for g in r['seg']:
            if 'x' in g: X.append(g['x']); F.append(f[g['st']//5:g['st']//5+100])
    X,F=np.array(X),np.array(F); n,T=X.shape; t=np.arange(T)*.1; print(name,'segments',n)
    ex=np.maximum(X-F,0); print(' fixed window: seconds, leftover extra rms cm, share of segments still >0.5 cm rms apart'); 
    for w in (5,10,20,30,40,60,80): print('  ',w/10,round(100*ex[:,w].mean()**.5,3),round(float((ex[:,w]>.25e-4).mean()),3))
    print(' adaptive: stop when rms to nominal < eps; mean seconds, 95th pct, share never stopped in 10 s, leftover extra rms cm at stop+1 s (stopped ones), share of stopped ones that are >0.5 cm apart (beyond floor) at any later time')
    for eps in (.001,.002,.004,.006,.01):
        hit=X<eps**2; any_=hit.any(1); k=np.where(any_,hit.argmax(1),T-1); later=np.array([ex[i,min(k[i]+10,T-1)] for i in range(n)]); wor=np.array([ex[i,k[i]:].max() for i in range(n)]); print('  ',eps*100,'cm',round(float(k.mean()/10),2),round(float(np.percentile(k,95)/10),2),round(float(1-any_.mean()),3),round(100*later[any_].mean()**.5,3),round(float((wor[any_]>.25e-4).mean()),3))
