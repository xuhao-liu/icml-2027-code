import json,sys,numpy as np
R=[]
import os
for f in sys.argv[1:]:
    if not os.path.exists(f): continue
    for k,v in json.load(open(f)).items(): R.append((f[:-5]+' '+k.replace('mb=1,irl=1,wg=3,cj=1,r=.5,','').replace('mb=1,irl=1,wg=3,upd=3,cj=1,',''),v))
F=np.array([v['fall'] for _,v in R]); on=np.flatnonzero(F.max(0)>.05); print('motions',on.tolist())
for n,v in R: print(f'{n[:52]:52s}',' '.join(f'{100*v["fall"][i]:4.0f}' for i in on),'| mean',round(100*np.mean(v['fall']),1),'| glob of the others',round(float(np.exp(np.mean([np.log(v['glob'][i]) for i in range(len(v['glob'])) if i not in on]))),2),'of these',round(float(np.exp(np.mean([np.log(v['glob'][i]) for i in on]))),1))
