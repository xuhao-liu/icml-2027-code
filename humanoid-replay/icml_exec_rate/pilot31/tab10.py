"""third blind test -> LaTeX rows (TEXSTART..TEXEND) and curve data (CVSTART..CVEND) for the paper; written before the test, prints what exists"""
import json,os,glob,numpy as np
G=lambda v:float(np.exp(np.log(np.array(v)).mean())); n=60; T=n*75
kd=np.array(json.load(open('names3.json'))['kind']); rg=np.random.default_rng(0); K=[np.flatnonzero(kd==c) for c in ('Interaction','Daily')]; B=np.concatenate([k[rg.integers(0,len(k),(4000,len(k)))] for k in K],1)
def J(f): f=f'b3_{f}.json'; return json.load(open(f)) if os.path.exists(f) else {}
def row(v,s=None): return dict(g=np.array(v['glob']),l=np.array(v['loc']),f=np.array(v['fall']),s=v['steps']/T if s is None else s)
def sel(f,t):
    c=[k for k in J(f) if t(k)]; return row(J(f)[c[0]]) if len(c)==1 else None
def seeds(p,x):
    r=[sel(f'Hs{s}{x}',lambda k:k.startswith(p)) for s in (100,201,202)]; r=[a for a in r if a]
    return dict(g=np.exp(np.mean([np.log(a['g']) for a in r],0)),l=np.exp(np.mean([np.log(a['l']) for a in r],0)),f=np.mean([a['f'] for a in r],0),s=r[0]['s'],k=len(r)) if r else None
def best(f,t):
    d=J(f); c=[k for k in d if t(k)]
    if not c: return None
    k=min(c,key=lambda k:G(d[k]['glob'])); print('best of',f,k); return row(d[k])
R={}
for x in ('','_h'):
    s=lambda p:(lambda k:k.startswith(p)); r=R[x]={}
    r['none']=sel(f'Hs100{x}',s('none')); r['ours7']=seeds('6 1 1',x); r['ours20']=seeds('9 1 2',x); r['ours50']=seeds('24 1 2',x)
    r['b20']=sel(f'Hb3{x}',s('3 3 2')); r['b50']=sel(f'Hb3{x}',s('8 3 2')); r['o20']=sel(f'Hold{x}',s('9 1 2')); r['o50']=sel(f'Hold{x}',s('24 1 2'))
    r['cm']=sel(f'Hcm{x}',s('9 1 2')); r['cu']=sel(f'Hcu{x}',s('9 1 2')); r['ca']=sel(f'Hca{x}',s('9 1 2')); r['one']=best(f'Hone{x}',s('one 1 ')); r['ilc']=sel(f'Hilc{x}',lambda k:k.endswith('best'))
    for a,b in (('ttco','seq:4'),('win40','icem:8'),('win18','icem:4')): r[a]=sel(f'Hws{x}',lambda k,b=b:b in k)
    for i in (1,2,4,8,16): r[f'cem{i}']=sel(f'Hcem{x}',s(f'cem {i} 40'))
    for a,b in (('fb','Afb'),('nf','Anf'),('nofb','Anofb'),('d30','D30'),('d100','D100'),('d300','D300')): r[a]=sel(b+x,s('9 1 2'))
    for a in ('upd','irl','wl','lam','js','rf','kp'): r['v_'+a]=sel(f'Avar{x}',lambda k,a=a:k.endswith('ab='+a))
c_=lambda v:f'{v:,.0f}'.replace(',','{,}')
def four(v): return f" & {c_(v['s'])} & {G(v['g']):.1f} & {G(v['l']):.1f} & {100*v['f'].mean():.1f}" if v else ' & & & & '
def two(v): return f" & {G(v['g']):.1f} & {G(v['l']):.1f}" if v else ' & & '
rows=lambda L,f:'\n'.join(r'\midrule' if q is None else q[1]+''.join(f(R[x][q[0]]) for x in ('','_h'))+r'\\' for q in L)
print('TEXSTART')
print('MainRows'); print(rows([('none','Not edited'),None,('ours7',r'\textbf{Ours-7}'),('ours20',r'\textbf{Ours-20}'),('ours50',r'\textbf{Ours-50}'),None,('one','Planning in the response, 1 replay'),('ilc','ILC, 20 replays'),('cm','Model-based ILC, 20 replays'),('cem16',r'Whole-motion search, $16\times40$'),('win40',r'Window search, $8\times40$'),('ttco',r'TTCO, $4\times80$')],four))
print('AblRows'); print(rows([('ours20','Full editor, three seeds'),('o20','Second version, no final check'),('b20','Best of three candidates'),None,('fb','Response learned with feedback'),('nf',r'\quad same data size, feedback off'),('nofb','No feedback model in the solve'),('v_upd','No update of the response'),None,('v_js','No shrinkage'),('v_lam',r'Constant $\lambda$'),('v_rf','No repeated replays'),('v_kp','Commands rated by the mean'),('v_irl',r'Squared errors, $\Omega=\mathrm{Id}$'),('v_wl',r'No first term in \cref{eq:joint}')],two))
print('DataRows'); print(rows([('cu','1{,}000 windows, constant, no update'),('cm','1{,}000 windows, constant'),('ca','all windows, constant'),('d30','30{,}000 windows'),('d100','100{,}000 windows'),('d300','300{,}000 windows'),('ours20','all windows, three seeds')],two))
print('MoreRows'); print(rows([('o20','Second version, 20 replays'),('o50','Second version, 50 replays'),('b20','Three candidates, 20 replays'),('b50','Three candidates, 50 replays'),('cu','Model-based ILC, no update'),('ca','Model-based ILC, all windows'),None]+[(f'cem{i}',rf'Whole-motion search, ${i}\times40$') for i in (1,2,4,8)]+[('win18',r'Window search, $4\times18$')],four))
P={}
for i in range(7,12):
    for x in ('','_h'):
        P[i,x]=dict(none=sel(f'P{i}{x}',lambda k:k.startswith('none')),ilc=sel(f'P{i}ilc{x}',lambda k:k.endswith('best')),cm=sel(f'P{i}cm{x}',lambda k:k.startswith('7 1 1')),cem=sel(f'P{i}cem{x}',lambda k:k.startswith('cem')),nom=sel(f'P{i}tr{x}',lambda k:'24 1 2' in k),ours=sel(f'P{i}{x}',lambda k:k.startswith('7 1 1')))
L=[('none','Not edited'),('ilc','ILC'),('cm','Model-based ILC'),('cem','Search'),('nom','Ours-50, nominal'),('ours',r'\textbf{Ours}')]
for nm,f,md in (('PlantRows',lambda v:G(v['g']),1),('PlantFalls',lambda v:100*v['f'].mean(),0)):
    print(nm)
    for k,t in L:
        s=t
        for x in ('','_h'):
            for i in range(7,12): v=P[i,x][k]; b=md and v and f(v)==min(f(u) for u in P[i,x].values() if u); s+=' & '+(((r'\textbf{%.1f}' if b else '%.1f')%f(v)) if v else '')
        print(s+r'\\')
print('TEXEND')
C={x or 'm':{k:[round(v['s']),round(G(v['g']),3)]+[round(float(q),3) for q in np.exp(np.quantile(np.log(v['g'])[B].mean(1),(.05,.95)))] for k,v in R[x].items() if v} for x in R}; print('CVSTART'+json.dumps(C)+'CVEND')
