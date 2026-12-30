import json,sys,numpy as np
# paired log ratios of all runs in the given files against the first; geo | local
R=[]
import os
for f in [f for f in sys.argv[1:] if os.path.exists(f)]:
    for k,v in json.load(open(f)).items():
        if k!='none': R.append((f[:-5]+' '+k.replace('mb=1,irl=1,wg=3,cj=1,r=.5,chk=0,','').replace('mb=1,irl=1,wg=3,upd=3,cj=1,r=.5,chk=0,','').replace('mb=1,irl=1,wg=3,lam=.003/.03/.3,upd=3,r=.5,cj=1,',''),v))
b=R[0][1]
for n,v in R:
    o=[]
    for q in ('glob','loc'):
        d=np.log(np.array(v[q])/np.array(b[q])); o.append(f'{np.exp(np.log(v[q]).mean()):.2f} ratio {np.exp(d.mean()):.3f} +-{d.std()/len(d)**.5:.3f}')
    print(f'{n[:75]:75s}',' | '.join(o),'| bias',round(float(np.mean(v['bias'])),2),'var',round(float(np.mean(v['var'])),2))
