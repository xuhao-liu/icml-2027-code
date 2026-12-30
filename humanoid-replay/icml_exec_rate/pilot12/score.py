"""scores pilots 12 and 13 by the frozen rules of PROTOCOL.md. Written while the runs had only printed `nominal` and par (1,40).
On the N=40 curve bits, total candidates and passes are all proportional to p, so each rule is an equivalent number of N=40 passes; linear interpolation, constant beyond p=12."""
import json,sys,numpy as np
def boot(f,n,k=4000,seed=0):
    r=np.random.default_rng(seed); v=np.array([f(r.integers(0,n,n)) for _ in range(k)]); return np.quantile(v,[.025,.975])
def law():
    d=json.load(open('law.json')); g=lambda nm:np.array(d[nm]['glob']); C=[1,2,4,8,12]; c=np.stack([g(f'par{p}_40_bake0.5') for p in C]); n=c.shape[1]; held=[(20,8),(20,16),(80,2),(80,4),(80,8),(160,1),(160,2),(160,4)]
    held=[(N,p) for N,p in held if f'par{p}_{N}_bake0.5' in d]; h=np.stack([g(f'par{p}_{N}_bake0.5') for N,p in held]); b0=np.log2(40/9)
    eq=dict(bits=[p*np.log2(N/9)/b0 for N,p in held],total=[p*N/40 for N,p in held],passes=[p for N,p in held])
    print('curve',dict(zip(C,c.mean(1).round(2)))); print('held ',[(x,round(float(y),2)) for x,y in zip(held,h.mean(1))])
    def err(ix): y=c[:,ix].mean(1); t=h[:,ix].mean(1); return {k:np.abs(np.interp(v,C,y)/t-1).mean() for k,v in eq.items()}
    e=err(np.arange(n)); print('error',{k:round(float(v),4) for k,v in e.items()})
    for k,v in eq.items(): print(f'  {k:7s}',np.round(np.interp(v,C,c.mean(1)),2))
    for k in ('total','passes'): print(f'bits/{k} {e["bits"]/e[k]:.2f}',boot(lambda ix:(lambda z:z['bits']/z[k])(err(ix)),n).round(2))
    print('L1','PASS' if e['bits']<=.08 and all(e['bits']<=.7*e[k] for k in ('total','passes')) else 'FAIL')
    if 'joint8_40_bake0.5' in d:
        j,a,b=g('joint8_40_bake0.5'),g('par1_40_bake0.5'),g('par8_40_bake0.5'); print('joint8',j.mean().round(2),'par1',a.mean().round(2),'par8',b.mean().round(2),'par8/joint8',(b.mean()/j.mean()).round(3),boot(lambda ix:b[ix].mean()/j[ix].mean(),n).round(2)); print('L2','PASS' if j.mean()>=a.mean() and b.mean()<=.75*j.mean() else 'FAIL')
def ens():
    d=json.load(open('ens.json')); a=np.array(d['par8_40_bake0.5']['glob']); R={}
    for k,v in d.items():
        x=np.array(v['glob']); q=boot(lambda ix:a[ix].mean()/x[ix].mean(),len(a)); print(f'{k:28s} {x.mean():6.2f} local {np.mean(v["loc"]):.2f} fall {100*np.mean(v["fall"]):.1f}% | par+bake/this {a.mean()/x.mean():.2f} [{q[0]:.2f},{q[1]:.2f}] better on {(a<x).sum()}/{len(a)}')
        if k[:3] in ('ens','seq'): R[k]=(a.mean()/x.mean(),q[1],x.mean())
    if len([k for k in R if k[:3]=='ens'])==4 and any(k[:3]=='seq' for k in R):
        b=min(R,key=lambda k:R[k][2]); e=min((k for k in R if k[:3]=='ens'),key=lambda k:R[k][2]); print('best',b,'| best ens',e); print('CONTROL','KEEP' if R[b][0]<=.8 and R[b][1]<1 else 'DROP' if R[e][2]<=1.1*a.mean() else 'IN BETWEEN')
{'law':law,'ens':ens}[sys.argv[1]]()