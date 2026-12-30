"""tables, figures and numbers of the new version from data/pack.txt (bl_* results of the frozen runs)"""
import json,zlib,base64,re,sys,numpy as np
O,L=json.loads(zlib.decompress(base64.b85decode(open('data/pack.txt').read().replace('\n','').strip())))
import os
if os.path.exists('data/delta.json'): O.update({k:v for k,v in json.load(open('data/delta.json')).items()})
W={'L':75,'G':50}; G=lambda v:float(np.exp(np.mean(np.log(v))))
def load(x):
    R={}
    for t in 'LG':
        for f,c in ((t+x,''),(t+'cm'+x,'const '),(t+'ws'+x,''),(t+'ilc'+x,''),(t+'s201'+x,'s201 '),(t+'s202'+x,'s202 ')):
            for k,v in O.get(f,{}).items():
                n=None
                for a,b in (('2 3 1','ours7'),('3 3 2','ours20'),('8 3 4','ours100'),('none','none')):
                    if k.startswith(a): n=c+b
                m=re.match(r'cem (\d+) 40',k)
                if m: n='cem'+m.group(1)
                if 'icem:8' in k: n='win40'
                if 'icem:4' in k: n='win18'
                if 'seq' in k: n='ttco'
                if k.startswith('ilc'): n='ilc '+k.split()[-1]
                if n: R.setdefault(n,{})[t]=v
    return {k:dict(g=np.array(v['L']['g']+v['G']['g']),l=np.array(v['L']['l']+v['G']['l']),f=np.array(v['L']['f']+v['G']['f']),s={t:v[t]['s']/(len(v[t]['g'])*W[t]) for t in 'LG'},t={t:v[t]['t'] for t in 'LG'},n=len(v['L']['g'])) for k,v in R.items() if len(v)==2}
R={x:load(x) for x in ('','_h')}
if __name__=='__main__':
    for x in R:
        print('tracker',x or 'holo')
        for k,v in sorted(R[x].items(),key=lambda a:-G(a[1]['g'])): n=v['n']; print(f"{k:16s} {v['s']['L']:7.0f}/{v['s']['G']:7.0f} | {G(v['g']):6.2f} [{G(v['g'][:n]):6.2f},{G(v['g'][n:]):6.2f}] | {G(v['l']):5.2f} | {100*v['f'].mean():5.1f}")
    for k,v in L.items():
        if isinstance(v,dict): print(k,v['gap']); print('\n'.join(v['geo']))
