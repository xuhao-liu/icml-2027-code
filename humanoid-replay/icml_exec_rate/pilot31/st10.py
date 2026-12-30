import json,numpy as np,sys
G=lambda v:float(np.exp(np.log(v).mean()))
kd=np.array(json.load(open('names3.json'))['kind'])
def J(f): return json.load(open(f'b3_{f}.json'))
for x in ('','_h'):
    S=[J(f'Hs{s}{x}') for s in (100,201,202)]; n=[k for k in S[0] if k.startswith('none')][0]; u=np.array(S[0][n]['fall']); bad=u>.5
    print(x or 'm','always',int(bad.sum()),kd[bad].tolist(),'mean fall there',u[bad].mean().round(3),'elsewhere',(100*u[~bad].mean()).round(2),'any',int((u>0).sum()))
    ws=J(f'Hws{x}'); w=np.array([ws[k] for k in ws if 'icem:8' in k][0]['fall']); print('  window: bad',w[bad].mean().round(3),'else',(100*w[~bad].mean()).round(2),'motions else >.5',int((w[~bad]>.5).sum()))
    for p in ('6 1 1','9 1 2','24 1 2'):
        a=np.array([[d[k]['fall'] for k in d if k.startswith(p)][0] for d in S]); m=a.mean(0); print('  ',p,'bad',m[bad].mean().round(3),'else',(100*m[~bad].mean()).round(2),'per seed',(100*a.mean(1)).round(2),'else motions with >.5 per seed',[(r[~bad]>.5).sum() for r in a],'largest else',np.sort(m[~bad])[-4:].round(2))
    # kinds
    a=np.exp(np.mean([np.log([d[k]['glob'] for k in d if k.startswith('24 1 2')][0]) for d in S],0)); z=np.array(S[0][n]['glob']); wg=np.array([ws[k] for k in ws if 'icem:8' in k][0]['glob'])
    for c in ('Interaction','Daily'): m=kd==c; print('  ',c,'none',round(G(z[m]),2),'ours50',round(G(a[m]),2),'window',round(G(wg[m]),2),'ratio',round(G(a[m]/wg[m]),3))
    # hard/easy split
    o=np.argsort(z); 
    for nm,m in (('easy half',o[:30]),('hard half',o[30:])): print('  ',nm,'none',round(G(z[m]),2),'ours50/window',round(G(a[m]/wg[m]),3))
    if bad.any(): m=~bad; print('  without always-fallers: none',round(G(z[m]),2),'ours50',round(G(a[m]),2),'window',round(G(wg[m]),2),'ratio',round(G(a[m]/wg[m]),3))
    m=np.arange(60); print('  better than unedited on',int((a<z).sum()),'worst ratio',np.sort(a/z)[-3:].round(2))
