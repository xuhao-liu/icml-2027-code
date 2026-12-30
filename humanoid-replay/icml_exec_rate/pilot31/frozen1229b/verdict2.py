"""verdicts of PROTOCOL2.md. usage: verdict2.py ''|_h"""
import json,sys,os,numpy as np
x=sys.argv[1] if len(sys.argv)>1 else ''; J=lambda f:json.load(open(f)) if os.path.exists(f) else {}
R={}
def nm(k):
    for a,b in (('6 1 1','Ours-7'),('9 1 2','Ours-20'),('24 1 2','Ours-50'),('3 3 2','first version 20'),('8 3 4','first version 100'),('none','unedited')):
        if k.startswith(a): return b
    if k.startswith('cem'): return 'whole-motion search '+k.split(':')[0][4:].replace(' ','x')
    for a,b in (('icem:8','window search 8x40'),('icem:4','window search 4x18'),('seq:4','TTCO 4x80'),('seq:8','TTCO 8x160')):
        if a in k: return b
    if k.startswith('ilc'): return 'ILC '+k.split()[-1]
    return k
for f,p in ((f'b2_H{x}.json',''),(f'b2_Hws{x}.json',''),(f'b2_Hcm{x}.json','const, '),(f'b2_Hilc{x}.json',''),(f'b2_Hbig{x}.json','')):
    for k,v in J(f).items(): R[p+nm(k)]={q:np.array(v[q]) for q in ('glob','loc','fall')}|{'st':v['steps']/(len(v['glob'])*75)}
n=60; rg=np.random.default_rng(0); B=rg.integers(0,n,(4000,n)); G=lambda v:float(np.exp(np.log(v).mean()))
def ratio(a,b,q='glob'): d=np.log(R[a][q]/R[b][q]); bs=d[B].mean(1); return tuple(round(float(v),3) for v in (np.exp(d.mean()),np.exp(np.quantile(bs,.05)),np.exp(np.quantile(bs,.95))))
for k,v in sorted(R.items(),key=lambda a:-G(a[1]['glob'])): assert len(v['glob'])==n; print(f"{k:28s} {v['st']:7.0f} | {G(v['glob']):6.2f} | {G(v['loc']):5.2f} | {100*v['fall'].mean():5.1f}")
riv=[k for k in ('whole-motion search 16x40','window search 8x40','TTCO 4x80') if k in R]; best=min(riv,key=lambda k:G(R[k]['glob'])); f=lambda k:100*R[k]['fall'].mean(); ok=lambda b:'PASS' if b else 'FAIL'; print('best rival',best)
for a in ('Ours-7','Ours-20','Ours-50','const, Ours-20','const, Ours-50','first version 20','first version 100'):
    for b in riv+['TTCO 8x160','first version 20','first version 100']:
        if a in R and b in R and a!=b: print(f'  {a:18s} / {b:26s} global',ratio(a,b),'local',ratio(a,b,'loc'),f'better on {int((R[a]["glob"]<R[b]["glob"]).sum())}/{n}')
r=ratio('Ours-50',best); print('R1',ok(r[0]<1 and r[2]<1),r); r=ratio('Ours-20',best); print('R2',ok(r[0]<=1),r); r=ratio('Ours-7',best); q=ratio('Ours-7','whole-motion search 16x40'); print('R3',ok(r[0]<=1.1 and q[2]<1),r,q)
o=('Ours-7','Ours-20','Ours-50'); print('R4',ok(all(f(a)<=f(b)+2 for a in o for b in('unedited',best))),{a:round(f(a),1) for a in o+('unedited',best)}); r=ratio('Ours-50',best,'loc'); print('R5',ok(r[0]<=1.05),r); r=ratio('Ours-20','first version 20'); print('R6',ok(r[2]<1),r)
if 'const, Ours-50' in R: r=ratio('const, Ours-50','whole-motion search 16x40'); print('R7',ok(r[0]<1),r)
c=[0,0,0]; df=[]; g_=lambda v:G(np.array(v['glob']))
for i in (4,5,6):
    a,tr,il=J(f'b2_P{i}{x}.json'),J(f'b2_P{i}tr{x}.json'),J(f'b2_P{i}ilc{x}.json')
    if not (a and tr and il): continue
    o=[v for k,v in a.items() if k[:5]=='7 1 1'][0]; u=a['none']; t=[v for k,v in tr.items() if '24 1 2' in k][0]; ib=[v for k,v in il.items() if k.endswith('best')][0]; h=lambda v:f"{g_(v):6.2f} ({100*np.mean(v['fall']):.1f}%)"
    print(f'robot P{i}: unedited {h(u)} nominal {h(t)} ILC-8 {h(ib)} ours-8 {h(o)}'); c=[c[j]+(g_(o)<g_(v)) for j,v in enumerate((u,t,ib))]; df.append(100*(np.mean(o['fall'])-np.mean(u['fall'])))
if len(df)==3: print('R8',ok(min(c)>=2),c); print('R9',ok(np.mean(df)<=2),np.round(df,1).tolist())