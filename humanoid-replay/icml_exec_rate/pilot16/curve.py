"""rate-error curves and the average rate ratio at equal error (log-linear interpolation, the BD-rate idea). usage: curve.py tagP tagE,tagS a.json b.json ..."""
import json,sys,numpy as np
d={}
for f in sys.argv[3:]: d.update(json.load(open(f)))
P=sys.argv[1]; O=sys.argv[2].split(','); n=len(next(iter(d.values()))['total']); a=np.arange(n)
def curve(t,i):
    x=[(np.mean([d[k]['total'][j] for j in i])**.5,(d[k]['H'] or 0)/5) for k in d if k.split('|')[0]==t and float(k.split('|')[1])>0]; x.sort(key=lambda z:z[1]); return np.array(x)
def ratio(t,i,m=40):
    p,q=curve(P,i),curve(t,i); f=lambda c:(np.minimum.accumulate(c[:,0]),np.log(c[:,1])); (ep,rp),(eq,rq)=f(p),f(q); lo,hi=max(ep.min(),eq.min()),min(ep.max(),eq.max())
    if hi<=lo: return np.nan,lo,hi
    L=np.linspace(lo,hi,m); g=lambda e,r:np.interp(-L,-e,r); return np.exp((g(ep,rp)-g(eq,rq)).mean()),lo,hi
if __name__=='__main__':
    for t in [P]+O: print(t,' '.join(f'{r:.3f} bit/s -> {e:.2f} cm;' for e,r in curve(t,a)),'no fixes',round(float(np.mean(d[f'{t}|-1|25']['total'])**.5),2))
    r=np.random.default_rng(0)
    for t in O: v=ratio(t,a); b=np.array([ratio(t,r.integers(0,n,n))[0] for _ in range(1000)]); print(f'rate of {P} / rate of {t} at equal error ({v[1]:.1f} to {v[2]:.1f} cm): {v[0]:.2f} [{np.nanquantile(b,.025):.2f},{np.nanquantile(b,.975):.2f}]  curves without overlap in {np.isnan(b).mean():.0%} of resamples')
