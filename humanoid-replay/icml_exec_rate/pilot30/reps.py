import json,glob,numpy as np
o='ref@30|2|5|4|.2'
for fn,suf,pat in (('../pilot29/C2.json','0.8/0.3','repm'),('../pilot29/C2h.json',None,'reph')):
    try: D=json.load(open(fn))
    except Exception as e: print(fn,e); continue
    ks=sorted({k.split('~')[1] for k in D if '~' in k}); print(fn,ks)
    suf=suf or ('0.25/0.0' if '0.25/0.0' in ks else ks[0])
    C={k[:-len('~'+suf)]:v for k,v in D.items() if k.endswith('~'+suf)}
    bs=['ref@cem:1,16','ref@cem:4,8','ref@cem:4,18','ref@cem:4,40','ref@cem:8,40']; W=75
    b=np.log([C[k]['steps']/(40*W) for k in bs]); Y=np.array([np.log(C[k]['glob']).mean() for k in bs]); print(np.exp(b).round(),np.exp(Y).round(2))
    def eq(t):
        for j in range(4):
            if Y[j]>=t>=Y[j+1]: return float(np.exp(b[j]+(b[j+1]-b[j])*(Y[j]-t)/(Y[j]-Y[j+1])))
    c=np.log(C[o]['glob']); st=C[o]['steps']/(40*W); print('C2',round(float(np.exp(c.mean())),2),'steps',st,'factor',round(eq(c.mean())/st,2))
    for f in [f'{pat}{i}.json' for i in (1,2,3)]:
        d=json.load(open(f)); k=[k for k in d if k.startswith('ref@30')][0]; g=np.log(d[k]['glob']); print(f,round(float(np.exp(g.mean())),2),'factor',round(eq(g.mean())/st,2),'mean |dln| per clip %.3f'%np.abs(g-c).mean(),'ratio to none %.3f'%np.exp(g.mean()-np.log(C['none']['glob']).mean()))
