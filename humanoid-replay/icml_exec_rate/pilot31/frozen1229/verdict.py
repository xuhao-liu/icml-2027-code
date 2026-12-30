"""verdicts of PROTOCOL.md. usage: verdict.py ''|_h     (prefix of the files: env PRE, default bl_)"""
import json,sys,re,os,numpy as np
x=sys.argv[1] if len(sys.argv)>1 else ''; P=os.environ.get('PRE','bl_'); L_='/home/user8/borderline_run_storage/lafan_g1_20261227/'
def used(log): return [int(v) for v in re.search(r'used \[(.*?)\]',open(log).read()).group(1).split(',')]
J=lambda f:json.load(open(f)) if os.path.exists(f) else {}
D={}
for t in 'LG':
    for f in (f'{P}{t}{x}.json',f'{P}{t}cm{x}.json',f'{P}{t}ws{x}.json',f'{P}{t}ilc{x}.json',f'{P}{t}s201{x}.json',f'{P}{t}s202{x}.json'):
        for k,v in J(f).items(): D.setdefault(({'cm':'cm|'}.get(f[len(P)+1:][:2],'')+('201|' if 's201' in f else '202|' if 's202' in f else '')+k),{})[t]=v
W={'L':75,'G':50}
def nm(k):
    c='const, ' if k.startswith('cm|') else 'seed '+k[:4] if k[:4] in('201|','202|') else ''; k=k.split('|')[-1]
    for a,b in (('2 3 1','Ours-7'),('3 3 2','Ours-20'),('8 3 4','Ours-100'),('none','unedited')):
        if k.startswith(a): return c+b
    m=re.match(r'cem (\d+) 40',k)
    if m: return f'whole-motion search {m.group(1)}x40'
    if 'icem:8' in k: return 'window search 8x40'
    if 'icem:4' in k: return 'window search 4x18'
    if 'seq' in k: return 'TTCO 4x80'
    if k.startswith('ilc'): return 'ILC '+k.split()[-1]
    return k
R={}
for k,v in D.items():
    if set(v)>={'L','G'}: R[nm(k)]={q:np.concatenate([np.array(v[t][q]) for t in 'LG']) for q in ('glob','loc','fall')}|{'st':{t:v[t]['steps']/(len(v[t]['glob'])*W[t]) for t in 'LG'}}|{'n':len(v['L']['glob'])}
z=np.load(L_+'lafB.npz',allow_pickle=True); n1=[str(z['name'][i]) for i in used(f'{P}L1{x}.log')]; g=[re.sub(r'[-_]?\d+$','',a) if a.count('_')>1 or '-' in a else a for a in n1]; nG=len(R['unedited']['glob'])-len(n1); gr=np.array(g+[f'g{i}' for i in range(nG)]); print('LAFAN1 names',n1,'groups',len(set(g)))
ug,gi=np.unique(gr,return_inverse=True); mem=[np.flatnonzero(gi==i) for i in range(len(ug))]; rg=np.random.default_rng(0); B=[]
for _ in range(4000): B.append(np.concatenate([rg.choice(mem[i],len(mem[i])) for i in rg.integers(0,len(ug),len(ug))]))
G=lambda v:float(np.exp(np.log(v).mean()))
def ratio(a,b,q='glob'): d=np.log(R[a][q]/R[b][q]); bs=np.array([d[i].mean() for i in B]); return np.exp(d.mean()),np.exp(np.quantile(bs,.05)),np.exp(np.quantile(bs,.95))
print('\nmethod, steps L/G, global all [L,G], local, falls % all [L,G]')
for k,v in sorted(R.items(),key=lambda a:-G(a[1]['glob'])): n=v['n']; print(f"{k:30s} {v['st']['L']:7.0f}/{v['st']['G']:7.0f} | {G(v['glob']):6.2f} [{G(v['glob'][:n]):6.2f},{G(v['glob'][n:]):6.2f}] | {G(v['loc']):5.2f} | {100*v['fall'].mean():5.1f} [{100*v['fall'][:n].mean():.1f},{100*v['fall'][n:].mean():.1f}]")
riv=[k for k in ('whole-motion search 16x40','window search 8x40','TTCO 4x80') if k in R]; best=min(riv,key=lambda k:G(R[k]['glob'])); f=lambda k:100*R[k]['fall'].mean(); ok=lambda b:'PASS' if b else 'FAIL'; print('\nbest rival',best)
for a in ('Ours-7','Ours-20','Ours-100','const, Ours-20','const, Ours-100'):
    for b in riv+['unedited']:
        if a in R: print(f'  {a:16s} / {b:26s} global %.3f [%.3f, %.3f]'%ratio(a,b),' local %.3f [%.3f, %.3f]'%ratio(a,b,'loc'),f' better on {int((R[a]["glob"]<R[b]["glob"]).sum())}/{len(gr)}')
r=ratio('Ours-100',best); print('N1',ok(r[0]<1 and r[2]<1),r); r=ratio('Ours-20',best); print('N2',ok(r[0]<=1.1),r)
print('N3',ok(all(f(a)<=f(b)+2 for a in('Ours-20','Ours-100') for b in('unedited',best))),{a:round(f(a),1) for a in('Ours-20','Ours-100','unedited',best)}); r=ratio('Ours-100',best,'loc'); print('N4',ok(r[0]<=1.05),r)
r=ratio('const, Ours-100','whole-motion search 16x40'); print('N5',ok(r[0]<1),r)
if os.path.exists(f'{P}i{x}.log'):
    t=open(f'{P}i{x}.log').read(); l=re.search(r'gap left.*?\(median over motions\) (.*)',t).group(1).split(); gap=dict(zip(l[::2],map(float,l[1::2]))); e={m.group(1):float(m.group(2)) for m in re.finditer(r'^(\S+) round 1 replays \d+ +\| geo +([\d.]+)',t,re.M)}; sc=[k for k in gap if k[0] in 'sS']; print('info gaps',gap,'\n errors',e); print('N6',ok(gap['J4']<=.05 and gap['J1']>.1)); print('N7',ok(all(gap[k]>.5 and e[k]>e['vec'] for k in sc)))
c=[0,0,0]; df=[]
for i in range(4):
    a=J(f'{P}P{i}{x}.json'); tr=J(f'{P}P{i}tr{x}.json'); il=J(f'{P}P{i}ilc{x}.json'); ce=J(f'{P}P{i}cem{x}.json')
    if not (a and tr and il): continue
    k=[q for q in a if q.startswith('7 1 1')][0]; o,u=a[k],a['none']; t=[v for q,v in tr.items() if '8 3 4' in q or '1 3 4' in q][0]; ib=[v for q,v in il.items() if q.endswith('best')][0]; cb=list(ce.values())[-1] if ce else None; h=lambda v:f"{G(np.array(v['glob'])):6.2f} ({100*np.mean(v['fall']):.1f}%)"
    print(f'robot P{i}: unedited {h(u)} nominal {h(t)} ILC-8 {h(ib)} search-8 {h(cb) if cb else ""} ours-8 {h(o)}'); g_=lambda v:G(np.array(v['glob'])); c=[c[j]+(g_(o)<g_(v)) for j,v in enumerate((u,t,ib))]; df.append(100*(np.mean(o['fall'])-np.mean(u['fall'])))
if df: print('N8',ok(min(c)>=3),c); print('N9',ok(np.mean(df)<=2),np.round(df,1).tolist())