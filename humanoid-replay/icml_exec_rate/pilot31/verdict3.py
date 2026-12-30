"""verdicts of PROTOCOL3.md. usage: verdict3.py ''|_h   reads b3_*.json = {config: {glob, loc, fall, spr: one number per motion; steps}}
rep = global error of the 64 judging replays (cm), written by the judge of edit7."""
import json,sys,os,numpy as np
x=sys.argv[1] if len(sys.argv)>1 else ''; n=60; SD=(100,201,202); miss=[]
def J(f):
    f=f'b3_{f}{x}.json'
    if not os.path.exists(f): miss.append(f); return {}
    return json.load(open(f))
def one(f,pre,test=None):
    d=J(f); c=[k for k in d if (test(k) if test else k.startswith(pre))]
    if len(c)!=1: miss.append(f'{f}: {pre} -> {len(c)} rows'); return None
    v=d[c[0]]; assert len(v['glob'])==n,(f,pre)
    if 'rep' in v: a=np.array(v['rep'],float); assert a.shape==(n,64),a.shape; v['spr']=np.ptp(a[:,:16],1)   # spread over the first 16 judging replays, as in the second test
    return {q:np.array(v[q],float) for q in ('glob','loc','fall','spr') if q in v}|{'st':v['steps']/(n*75)}
def best(f,test):   # the best row of a rival that was run with several settings (chosen after the fact, in its favour)
    d=J(f); c=[k for k in d if test(k)]
    if not c: miss.append(f'{f}: no row'); return None
    k=min(c,key=lambda k:np.log(d[k]['glob']).mean()); v=d[k]; print(f'   best setting of {f}: {k}'); return {q:np.array(v[q],float) for q in ('glob','loc','fall','spr') if q in v}|{'st':v['steps']/(n*75)}
def seeds(pre):
    r=[one(f'Hs{s}',pre) for s in SD]
    if None in r: return None
    m=lambda q:np.mean([a[q] for a in r],0); g=lambda q:np.exp(np.mean([np.log(a[q]) for a in r],0))
    return dict(glob=g('glob'),loc=g('loc'),fall=m('fall'),st=r[0]['st'],each=[float(np.exp(np.log(a['glob']).mean())) for a in r])|({'spr':[a['spr'] for a in r]} if all('spr' in a for a in r) else {})
R={'unedited':one('Hs100','none'),'Ours-7':seeds('6 1 1'),'Ours-20':seeds('9 1 2'),'Ours-50':seeds('24 1 2'),
 'window search':one('Hws','',lambda k:'icem:8' in k),'TTCO':one('Hws','',lambda k:'seq:4' in k),'whole-motion search':one('Hcem','',lambda k:k.startswith('cem 16 40')),
 'three candidates 20':one('Hb3','3 3 2'),'three candidates 50':one('Hb3','8 3 2'),'second version 20':one('Hold','9 1 2'),'second version 50':one('Hold','24 1 2'),
 'model-based ILC':one('Hcm','9 1 2'),'model-based ILC, no update':one('Hcu','9 1 2'),'model-based ILC, all windows':one('Hca','9 1 2'),'model only':best('Hone',lambda k:k.startswith('one 1 ')),'ILC':one('Hilc','',lambda k:k.endswith('best'))}
if miss: print('MISSING',miss)
R={k:v for k,v in R.items() if v}; G=lambda v:float(np.exp(np.log(v).mean()))
rg=np.random.default_rng(0); kd=np.array(json.load(open('names3.json'))['kind']); assert len(kd)==n; K=[np.flatnonzero(kd==c) for c in ('Interaction','Daily')]; assert [len(k) for k in K]==[29,31]; B=np.concatenate([k[rg.integers(0,len(k),(20000,len(k)))] for k in K],1)   # bootstrap within the two kinds
def ratio(a,b,q='glob'): d=np.log(R[a][q]/R[b][q]); bs=np.exp(d[B].mean(1)); c=lambda p:round(float(np.quantile(bs,p)),3); return round(float(np.exp(d.mean())),3),(c(.05),c(.95)),(c(.025),c(.975)),f'{int((d<0).sum())}/{n}'
def dfall(a,b): d=100*(R[a]['fall']-R[b]['fall']); bs=d[B].mean(1); return round(float(d.mean()),2),(round(float(np.quantile(bs,.05)),2),round(float(np.quantile(bs,.95)),2)),f'more on {int((d>0).sum())}, fewer on {int((d<0).sum())}'
frag=lambda k:round(float(np.mean([((s>50)&~(R['unedited']['spr']>50)).sum() for s in np.atleast_2d(np.array(R[k]['spr']))])),2) if 'spr' in R[k] and 'spr' in R['unedited'] else None   # mean over seeds
for k,v in sorted(R.items(),key=lambda a:-G(a[1]['glob'])): print(f"{k:30s} {v['st']:7.0f} | {G(v['glob']):6.2f} | {G(v['loc']):5.2f} | falls {100*v['fall'].mean():5.2f} | fragile {frag(k)}",[round(z,2) for z in v.get('each',[])] or '')
ok=lambda b:'PASS' if b else 'FAIL'; O=('Ours-7','Ours-20','Ours-50'); S3=('TTCO','window search','whole-motion search'); have=lambda *k:all(i in R for i in k)
if have(*O,*S3,'unedited'):
    r={b:ratio('Ours-50',b) for b in S3}; print('R1',ok(all(v[1][1]<1 for v in r.values())),r)
    r=ratio('Ours-20','window search'); print('R2',ok(r[0]<=1),r); r=ratio('Ours-7','window search'); q=ratio('Ours-7','whole-motion search'); print('R3',ok(r[0]<=1.1 and q[1][1]<1),r,q)
    r={(a,b):dfall(a,b) for a in O for b in ('unedited','window search')}; print('R4',ok(all(v[0]<=1 for v in r.values()))); [print('    ',*k,*v) for k,v in r.items()]
    r=ratio('Ours-50','window search','loc'); print('R5',ok(r[0]<=1.05),r)
    f=frag('Ours-50'),frag('Ours-20'); print('R10','no data' if None in f else ok(f[0]<=1 and f[1]<=2),f)
if have('Ours-20','model-based ILC'): r=ratio('Ours-20','model-based ILC'); print('R6',ok(r[1][1]<1),r)
if have('Ours-20','second version 20'): r=ratio('Ours-20','second version 20'); print('R7',ok(r[1][1]<1),r)
for a,b in (('Ours-20','three candidates 20'),('Ours-50','three candidates 50'),('Ours-50','second version 50'),('Ours-20','model-based ILC, all windows'),('model-based ILC','model-based ILC, no update'),('Ours-20','model only')):
    if have(a,b): print('  no rule:',a,'/',b,ratio(a,b),'local',ratio(a,b,'loc')[0],'falls',dfall(a,b)[0])
al,df=[],[]
for i in range(7,12):
    e={'ours':one(f'P{i}','7 1 1'),'unedited':one(f'P{i}','none'),'nominal':one(f'P{i}tr','',lambda k:'24 1 2' in k),'ILC':one(f'P{i}ilc','',lambda k:k.endswith('best')),'model-based ILC':one(f'P{i}cm','7 1 1'),'search':one(f'P{i}cem','',lambda k:k.startswith('cem'))}
    if None in e.values(): continue
    g={k:G(v['glob']) for k,v in e.items()}; al.append(all(g['ours']<g[k] for k in g if k!='ours')); df.append(100*float((e['ours']['fall']-e['unedited']['fall']).mean())); print(f'P{i}',{k:(round(g[k],2),round(100*float(e[k]['fall'].mean()),1)) for k in e})
if len(al)==5: print('R8',ok(sum(al)>=4),al); print('R9',ok(np.mean(df)<=1 and max(df)<=3),np.round(df,1).tolist())
else: print('robots incomplete',len(al))