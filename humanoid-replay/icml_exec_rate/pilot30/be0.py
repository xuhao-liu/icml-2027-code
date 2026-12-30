import json,glob,numpy as np
C={k[:-len('~0.8/0.3')]:v for k,v in json.load(open('../pilot29/C2.json')).items() if k.endswith('0.8/0.3')}; bs=['ref@cem:1,16','ref@cem:4,8','ref@cem:4,18','ref@cem:4,40','ref@cem:8,40']; W=75
b=np.log([C[k]['steps']/(40*W) for k in bs]); Y=np.array([np.log(C[k]['glob']).mean() for k in bs]); o='ref@30|2|5|4|.2~0.8/0.3'
def eq(t):
    for j in range(4):
        if Y[j]>=t>=Y[j+1]: return float(np.exp(b[j]+(b[j+1]-b[j])*(Y[j]-t)/(Y[j]-Y[j+1])))
for f in sorted(glob.glob('m0_*-*.json'))+['km_1600.json']:
    d=json.load(open(f)); k=[k for k in d if k.startswith('ref@30')][0]; n=int(f.split('_')[1].split('-')[0].split('.')[0]); g=np.log(d[k]['glob']).mean(); s=eq(g); print(f,round(float(np.exp(g)),2),'ratio to no edit %.3f'%np.exp(g-np.log(C['none']['glob']).mean()),'search steps',round(s),'break-even',round(n*985/(W*(s-940)),2))
