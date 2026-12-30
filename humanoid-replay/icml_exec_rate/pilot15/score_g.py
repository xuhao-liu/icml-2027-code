"""does the error after p passes with g windows selected together equal the error of split selection after p*g^-beta passes? usage: score_g.py run.json [run2.json ...] (same clips)"""
import json,sys,numpy as np
d={}
for f in sys.argv[1:]: d.update(json.load(open(f)))
K={tuple(map(int,k.split(':')[1].split(','))):np.array(v['cost']) for k,v in d.items() if k.startswith('grp')}; ref=K[(40,9,1)]; P=np.arange(len(ref)); n=ref.shape[1]; gs=sorted(g for N,e,g in K if N==40 and e==9 and g>1); rms=lambda c,i:np.sqrt(c[:,i].mean(1))
def err(i,beta): f=rms(ref,i); return np.mean([np.abs(np.interp(P[1:]*float(g)**-beta,P,f)/rms(K[(40,9,g)],i)[1:]-1).mean() for g in gs])
B=np.linspace(-.1,1.3,71); fit=lambda i:B[np.argmin([err(i,b) for b in B])]
a=np.arange(n); r=np.random.default_rng(0); I=[r.integers(0,n,n) for _ in range(1000)]
print('clips',n,'groups',gs); print('split by pass',rms(ref,a).round(2))
for g in gs: print(f'g {g:2d} measured {rms(K[(40,9,g)],a).round(2)}\n     law 1/2  {np.interp(P*g**-.5,P,rms(ref,a)).round(2)}  first-pass progress {(rms(K[(40,9,g)],a)[0]-rms(K[(40,9,g)],a)[1])/(rms(ref,a)[0]-rms(ref,a)[1]):.2f} (law {g**-.5:.2f})')
e={k:err(a,b) for k,b in dict(sqrt=.5,bits=1.,passes=0.).items()}; print('mean relative error',{k:round(float(v),4) for k,v in e.items()}); f=[fit(i) for i in I]; q=np.quantile(f,[.025,.975]); print(f'best exponent {fit(a):.2f} [{q[0]:.2f},{q[1]:.2f}]')
print('GROUP LAW','PASS' if e['sqrt']<=.05 and e['sqrt']<=.5*min(e['bits'],e['passes']) and q[0]>=.35 and q[1]<=.65 else 'FAIL')
c={9:None}
def inten(N,ne): x=np.sort(np.random.default_rng(0).standard_normal((100000,N)),1); return x[:,-ne:].mean()
for (N,ne,g) in sorted(K):
    if g==1 and (N,ne)!=(40,9): s=inten(N,ne)/inten(40,9); m=rms(K[(N,ne,1)],a); print(f'N {N} Ne {ne}: measured {m.round(2)} | intensity law (x{s:.2f}) {np.interp(P*s,P,rms(ref,a)).round(2)}')