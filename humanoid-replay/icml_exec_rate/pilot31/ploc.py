import json,numpy as np
G=lambda v:float(np.exp(np.log(np.array(v)).mean()))
for x in ('','_h'):
    T={}
    for i in range(7,12):
        def one(f,t): d=json.load(open(f'b3_{f}{x}.json')); c=[k for k in d if t(k)]; assert len(c)==1,(f,c); return d[c[0]]
        e={'unedited':one(f'P{i}',lambda k:k.startswith('none')),'ILC':one(f'P{i}ilc',lambda k:k.endswith('best')),'mbILC':one(f'P{i}cm',lambda k:k.startswith('7 1 1')),'search':one(f'P{i}cem',lambda k:k.startswith('cem')),'nominal':one(f'P{i}tr',lambda k:'24 1 2' in k),'ours':one(f'P{i}',lambda k:k.startswith('7 1 1'))}
        for k,v in e.items(): T.setdefault(k,[]).append((round(G(v['glob']),1),round(G(v['loc']),1)))
    for k,v in T.items(): print(x,k,'glob',[a for a,_ in v],'loc',[b for _,b in v])
