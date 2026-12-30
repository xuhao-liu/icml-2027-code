"""scores pilot 17 by the frozen rules as amended (written before f.log existed). usage: score17.py n.json f.json f2.json f10.json [tag prefix]"""
import json,sys,numpy as np
n_=json.load(open(sys.argv[1])); d={}
for f in sys.argv[2:5]: d.update(json.load(open(f)))
x=sys.argv[5] if len(sys.argv)>5 else 'n'; P,E,S=[f'{x}_{t}_bake0.5' for t in ('par8_40','ens04_80_4','seq04_80_40_20')]; n=len(d[f'{P}|-1|25']['total']); a=np.arange(n); r=np.random.default_rng(0); I=[r.integers(0,n,n) for _ in range(4000)]; q=lambda v:np.quantile(v,[.025,.975]).round(3); G=[10,20,30,45,70,100]; Y=[10,25,50]; TT=60.
def code(h,every): h=np.array(h,float); o=h.sum(0)-h+.5; L=-np.log2(o/o.sum(1,keepdims=True)); return (h*L).sum(1)/h.sum(1)/(every/5)
RT={(t,g,y):code(d[f'{t}|{g}|{y}']['hist'],y) for t in (P,E,S) for g in G for y in Y}; ER={(t,g,y):np.array(d[f'{t}|{g}|{y}']['total']) for t in (P,E,S) for g in [-1,0]+G for y in Y if f'{t}|{g}|{y}' in d}; H=lambda t,g,y,i:RT[t,g,y][i].mean(); T=lambda t,g,y,i:ER[t,g,y][i].mean()**.5
for t in (P,E,S):
    print(f'{t}: no fixes {T(t,-1,25,a):.2f} exact every 5 s {T(t,0,25,a):.2f} local {np.mean(d[f"{t}|-1|25"]["loc"]):.2f} worst falls {100*max(np.mean(v["fall"]) for k,v in d.items() if k.startswith(t)):.1f}%')
    for y in Y: print(f'   every {y/5:g} s: '+'; '.join(f'{g} cm {H(t,g,y,a):.3f} bit/s {T(t,g,y,a):.2f}' for g in G))
def need(pts,level):
    """lowest rate that reaches `level`: points sorted by rate, running minimum of the error, log rate linear in error"""
    p=sorted(pts); e=np.minimum.accumulate([z[1] for z in p]); h=np.log([z[0] for z in p])
    if e[0]<=level: return np.exp(h[0])
    for k in range(1,len(e)):
        if e[k]<=level: w=(e[k-1]-level)/(e[k-1]-e[k]); return np.exp(h[k-1]+w*(h[k]-h[k-1]))
    return np.inf
T1=T1b=True
for t in (E,S): f=lambda i:need([(H(P,g,25,i),T(P,g,25,i)) for g in G],T(t,20,25,i))/H(t,20,25,i); v=f(a); c=q([f(i) for i in I]); print(f'T1 every 5 s: bits of P / bits of {t} at its 20 cm error {T(t,20,25,a):.2f} cm: {v:.3f} {c}'); T1&=v<=1/3 and c[1]<=.6
def env(t,R,i): v=[T(t,g,y,i) for g in G for y in Y if H(t,g,y,i)<=R]; return min(v) if v else np.inf
for t in (E,S): f=lambda i:need([(H(P,g,y,i),T(P,g,y,i)) for g in G for y in Y],env(t,.1,i))/.1; v=f(a); c=q([f(i) for i in I]); print(f'T1b best period: rate of P / 0.1 bit/s at the error {env(t,.1,a):.2f} cm of {t}: {v:.3f} {c}'); T1b&=v<=.5 and c[1]<=.8
g=lambda t:np.array(n_[t[len(x)+1:]]['glob']); b=min((E,S),key=lambda t:g(t).mean()); f=lambda i:g(P)[i].mean()/g(b)[i].mean(); c=q([f(i) for i in I]); T2=f(a)<=.85 and c[1]<1; print(f'T2 world error without fixes: P {g(P).mean():.2f} E {g(E).mean():.2f} S {g(S).mean():.2f}, ratio to the best {f(a):.2f} {c}, better on {(g(P)<g(b)).sum()}/{n}')
f=lambda i:T(P,20,25,i)/T(P,0,25,i); T3=f(a)<=1.1 and H(P,20,25,a)<=.3; print(f'T3 {f(a):.3f} {q([f(i) for i in I])} at {H(P,20,25,a):.3f} bit/s')
lag=np.array(d[f'{P}|-1|25']['lags'])/50; V=lambda t,i:np.array(d[f'{t}|-1|25']['inc'])[:,i].mean(1); ex=lambda i:np.polyfit(np.log(lag),np.log(V(P,i)),1)[0]; W=lambda t,i:(V(t,i)[4]-V(t,i)[2])/12
def bound(w,R): # finite-horizon Gaussian bound: reverse water-filling for a Wiener process on [0,TT]
    l=w*TT/(np.pi**2*(np.arange(1,4000)-.5)**2); lo,hi=1e-6,l[0]
    for _ in range(80): m=(lo*hi)**.5; b_=np.maximum(0,.5*np.log2(l/m)).sum(); lo,hi=(m,hi) if b_>R*TT else (lo,m)
    return np.minimum(l,hi).sum()
gap={(t,k,y):np.mean(d[f'{t}|{k}|{y}']['spread'])/bound(W(t,a),H(t,k,y,a)) for t in (P,E,S) for k in G for y in Y}; T4=.9<=ex(a)<=1.2 and min(gap.values())>=1; print(f'T4 exponent {ex(a):.2f} {q([ex(i) for i in I])}; spread variance over the finite-horizon bound: min {min(gap.values()):.2f} {min(gap,key=gap.get)} max {max(gap.values()):.2f}; W '+' '.join(f'{W(t,a):.1f} {q([W(t,i) for i in I])}' for t in (P,E,S)))
print(' '.join(f'{k} {"PASS" if v else "FAIL"}' for k,v in dict(T1=T1,T1b=T1b,T2=T2,T3=T3,T4=T4).items()),'| measured role of information theory:','YES' if T1 and T1b and T3 and T4 else 'NO')
