import json,os,numpy as np
G=lambda v:float(np.exp(np.log(np.array(v)).mean()))
for x in ('','_h'):
    for lv in ('b3','nza','nzb'):
        r=[]
        for i in range(7,12):
            f=f'{lv}_P{i}{x}.json'
            if not os.path.exists(f): r.append(None); continue
            d=json.load(open(f)); k=[k for k in d if k.startswith('7 1 1')]; assert len(k)==1; v=d[k[0]]; r.append((round(G(v['glob']),1),round(G(v['loc']),1),round(100*float(np.mean(v['fall'])),1),round(G(v['glob']),3)))
        print(x or 'H',lv,'glob',[a and a[0] for a in r],'loc',[a and a[1] for a in r],'falls',[a and a[2] for a in r],[a and a[3] for a in r])
