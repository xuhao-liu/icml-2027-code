"""Part A verdicts (PROTOCOL.md): A1 floor, A2 stepping clock, A3 added steps"""
import json,sys,numpy as np
D='/data/private/user8/opensource/icml_exec_rate/pilot3/'; rng=np.random.default_rng(0)
for name in sys.argv[1:]:
    R=[json.loads(l) for l in open(D+f'A_{name}.jsonl')]; bad=[r for r in R if 'error' in r]; fe=[r for r in R if 'fell' in r]; G=[r for r in R if 'seg' in r]; print(f'== {name}: clips {len(R)}, errors {len(bad)}, sequential falls {len(fe)}, used {len(G)}',bad[:1])
    s,l=[np.array([r[k] for r in G]) for k in('small','large')]; q=lambda f:np.percentile([f(rng.integers(0,len(G),len(G))) for _ in range(1000)],[2.5,97.5]).round(3); f=lambda i:(l[i].mean()/s[i].mean())**.5; a=np.arange(len(G)); print(f'A1 late floor cm: small start noise {100*s.mean()**.5:.2f}, large {100*l.mean()**.5:.2f}, ratio {f(a):.3f} {q(f)}; per-clip median cm {100*np.median(s**.5):.2f} / {100*np.median(l**.5):.2f}'); print('   growth of 1e-6 rad noise, rms cm at .1 .5 1 2 4 8 16 s',(100*np.array([r['growth'] for r in G]).mean(0)**.5).round(3))
    X=[];N=[];C=[];F=[]
    for k,r in enumerate(G):
        fl=np.array(r['floor'])
        for g in r['seg']:
            if 'x' in g: X.append(g['x']); N.append(g['n']); C.append(k); F.append(fl[g['st']//5:g['st']//5+len(g['x'])])
    X,N,C,F=map(np.array,(X,N,C,F)); T=np.arange(X.shape[1])*.1; print('segments',len(X),'falls after a reference start',sum('fell' in g for r in G for g in r['seg']),'| extra energy 1e-4 m^2 at 0 .5 1 2 3 4 6 8 s',[(round(1e4*float((X-F)[:,int(t*10)].mean()),2)) for t in(0,.5,1,2,3,4,6,8)],'| median',[(round(1e4*float(np.median((X-F)[:,int(t*10)])),3)) for t in(0,.5,1,2,3,4,6,8)])
    E=X-F; cols=((0,0),(1,1),(2,2),(3,99))
    print('extra energy (1e-4 m^2) by time and both-feet re-plants 0 | 1 | 2 | 3+   mean (median) [segments]')
    for lo,hi in ((.5,1),(1,2),(2,4),(4,6),(6,9.9)):
        w=(T>=lo)&(T<hi); row=[]
        for x,y in cols:
            m=(N>=x)&(N<=y)&w[None]; seg=[E[i][m[i]].mean() for i in range(len(E)) if m[i].any()]; row.append(f'{1e4*np.mean(seg):6.2f} ({1e4*np.median(seg):5.2f}) [{len(seg):3d}]' if seg else ' '*22)
        print(f'  {lo}-{hi}s',' | '.join(row))
    w=(T>=2)&(T<4)
    def ratio(ix):
        z=[];o=[]
        for k in ix:
            for i in idx[k]:
                m0=(N[i]==0)&w; m3=(N[i]>=3)&w
                if m0.any(): z.append(E[i][m0].mean())
                if m3.any(): o.append(E[i][m3].mean())
        return np.mean(z)/max(np.mean(o),1e-9),np.median(z)/max(np.median(o),1e-9)
    idx={k:np.flatnonzero(C==k) for k in range(len(G))}; b=np.array([ratio(rng.integers(0,len(G),len(G))) for _ in range(1000)]); r0=ratio(a); print(f'A2 2-4 s, 0 vs 3+ re-plants: mean ratio {r0[0]:.2f} [{np.percentile(b[:,0],2.5):.2f},{np.percentile(b[:,0],97.5):.2f}], median ratio {r0[1]:.2f}  RULE mean ratio >= 2 and lower bound > 1:',r0[0]>=2 and np.percentile(b[:,0],2.5)>1)
    A=[(k,g['x'],g['xs'],g['fs'],np.array(r['floor'])[g['st']//5:]) for k,r in enumerate(G) for g in r['seg'] if 'xs' in g]; print('A3 standing windows',len(A),'of which clips',len({x[0] for x in A}),'edited runs that fell',sum('steps_fell' in g for r in G for g in r['seg']))
    if len(A)>4:
        t=[5,10,20,30,40,50]; u=np.array([[x[1][j]-x[4][j] for j in t] for x in A]); v=np.array([[x[2][j]-x[3][j] for j in t] for x in A]); print('   extra energy 1e-4 m^2 at',[j/10 for j in t],'s  unedited',(1e4*u.mean(0)).round(2),'with steps',(1e4*v.mean(0)).round(2),'medians',(1e4*np.median(u,0)).round(2),(1e4*np.median(v,0)).round(2)); K=np.array([x[0] for x in A]); uu,vv=[np.array([np.mean(x[c][37:44])-np.mean(x[d][37:44]) for x in A]) for c,d in((1,4),(2,3))]; cl=np.unique(K); B=[]
        for _ in range(1000): j=np.concatenate([np.flatnonzero(K==k) for k in rng.choice(cl,len(cl))]); B.append(1-vv[j].mean()/uu[j].mean())
        red=1-vv.mean()/uu.mean(); print(f'   reduction at 4 s {100*red:.0f}% [{100*np.percentile(B,2.5):.0f},{100*np.percentile(B,97.5):.0f}]  RULE >= 40%:',red>=.4)