"""verdict of test C2, whole commands on the third source. usage: anC2.py feedback(0.25/0 | 0.8/0.3) first motions.npz file.json[,more.json]      bootstrap over source files, then clips inside a file"""
import sys,json,re,numpy as np
fb,first,src=sys.argv[1],int(sys.argv[2]),sys.argv[3]; R={}
for f in sys.argv[4].split(','):
    for k,v in json.load(open(f)).items(): R.setdefault(k,v)
R={k[:-len('~'+fb)]:v for k,v in R.items() if k.endswith('~'+fb)}; m=len(R['none']['glob']); W=75
z=np.load(src); n=z['n']; s0=np.cumsum(n)-n; q=z['q']; T=1500; O=np.array([i for i in np.flatnonzero(n>=T+5) if np.abs(2*(q[s0[i]:s0[i]+T,3]*q[s0[i]:s0[i]+T,5]-q[s0[i]:s0[i]+T,4]*q[s0[i]:s0[i]+T,6])).max()<np.sin(np.pi/3)]); np.random.default_rng(11).shuffle(O); O=O[first:first+m]; fl=np.array([re.sub(r'[#:_/]*\d+$','',str(x)) for x in z['name'][O]]) if len(set(z['name'][O]))==m else np.array([str(x) for x in z['name'][O]]); U,g=np.unique(fl,return_inverse=True); print('clips',m,'files',len(U),dict(zip(*np.unique(z['cat'][O],return_counts=True))))
r=np.random.default_rng(0); G=[np.flatnonzero(g==i) for i in range(len(U))]; IX=[np.concatenate([G[i][r.integers(0,len(G[i]),len(G[i]))] for i in r.integers(0,len(U),len(U))]) for _ in range(5000)]; gm=lambda x:float(np.exp(np.log(x).mean())); A={k:{a:np.array(v[a]) for a in ('glob','loc','fall')} for k,v in R.items()}
for k,v in A.items(): print(f"{k:28s} | global {v['glob'].mean():6.2f} geometric {gm(v['glob']):6.2f} | local {v['loc'].mean():5.2f} geometric {gm(v['loc']):5.2f} | falls {100*v['fall'].mean():5.2f}% | robot-steps per window {R[k]['steps']/(m*W):6.0f}")
o=next(k for k in A if k.startswith('ref@30')); X={}
for k in A:
    if k==o: continue
    t=[]
    for a in ('glob','loc'): x=np.log(A[o][a])-np.log(A[k][a]); b=np.exp([x[i].mean() for i in IX]); t+=[np.exp(x.mean()),np.quantile(b,.05),np.quantile(b,.95),(x<0).mean()]
    X[k]=t; print(f'ours / {k:26s} global {t[0]:.3f} [{t[1]:.3f},{t[2]:.3f}] better on {100*t[3]:.0f}% | local {t[4]:.3f} [{t[5]:.3f},{t[6]:.3f}] better on {100*t[7]:.0f}%')
P=lambda v:'PASS' if v else 'FAIL'; st=lambda k:R[k]['steps']/(m*W); need=['ref@cem:1,16','ref@cem:4,8','ref@seq:2,16,40,20']; il=[k for k in X if k[:3]=='ilc']; mn=[k for k in X if 'mean' in k]
print(f"D1 {P(X['none'][2]<.85 and X['none'][6]<1)} against feedback alone: global upper < .85, local upper < 1")
if all(k in X for k in need) and il: print(f"D2 {P(all(X[k][2]<1 for k in need+il) and all(X[k][6]<1.05 for k in need))} against the cheap rivals (at most 2500 steps) {need+il}: global upper < 1 for all, local upper < 1.05 for the searches")
bs=['ref@cem:1,16','ref@cem:4,8','ref@cem:4,18','ref@cem:4,40','ref@cem:8,40']
if all(k in X for k in bs):
    b=np.log([st(k) for k in bs]); Y=np.stack([np.log(A[k]['glob']) for k in bs]); y=np.log(A[o]['glob'])
    def eq(i):
        c=np.minimum.accumulate(Y[:,i].mean(1)); t=y[i].mean()
        if t>=c[0]: return np.exp(b[0])
        for j in range(4):
            if c[j]>=t>=c[j+1] and c[j]>c[j+1]: return float(np.exp(b[j]+(b[j+1]-b[j])*(c[j]-t)/(c[j]-c[j+1])))
        return np.exp(b[-1])
    B=[eq(i) for i in IX]; print(f"D3 {P(np.quantile(B,.05)>3*st(o))} steps the checked parallel search needs for our global error: {eq(np.arange(m)):.0f} [{np.quantile(B,.05):.0f},{np.quantile(B,.95):.0f}] ({st(bs[-1]):.0f} = never reached), lower must be > {3*st(o):.0f} = 3 x ours")
d=100*(A[o]['fall'].mean()-A['none']['fall'].mean()); print(f'D4 {P(d<=1)} falls at most 1 point above the unedited reference ({d:+.2f})')
if mn: print(f"D5 {P(all(X[k][2]<1 for k in mn))} against one response for all windows: global upper < 1")
