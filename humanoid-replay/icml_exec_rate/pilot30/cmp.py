"""paired comparisons on the clips of C2: every arm of the later runs against our editor and against parallel search. bootstrap over source files, then clips"""
import json,re,os,numpy as np
z=np.load('/home/user8/borderline_run_storage/lafan_g1_20261227/lafB.npz'); n=z['n']; s0=np.cumsum(n)-n; q=z['q']; T=1500; O=np.array([i for i in np.flatnonzero(n>=T+5) if np.abs(2*(q[s0[i]:s0[i]+T,3]*q[s0[i]:s0[i]+T,5]-q[s0[i]:s0[i]+T,4]*q[s0[i]:s0[i]+T,6])).max()<np.sin(np.pi/3)]); np.random.default_rng(11).shuffle(O); nm=z['name']; fl=np.array([re.sub(r'[#:_/]*\d+$','',str(x)) for x in nm[O]])[:40]
U,g=np.unique(fl,return_inverse=True); r=np.random.default_rng(0); G=[np.flatnonzero(g==i) for i in range(len(U))]; IX=[np.concatenate([G[i][r.integers(0,len(G[i]),len(G[i]))] for i in r.integers(0,len(U),len(U))]) for _ in range(4000)]
CEM=['ref@cem:1,16','ref@cem:4,8','ref@cem:4,18','ref@cem:4,40','ref@cem:8,40']; ST=np.log([992,1984,3344,6720,13120])
def need(y,c):
    if y>=c[0]: return 992.
    for i in range(4):
        if c[i]>=y>=c[i+1]: return float(np.exp(ST[i]+(c[i]-y)/(c[i]-c[i+1])*(ST[i+1]-ST[i])))
    return 13120.
for t,ref,fb,off in (('HoloMotion','../pilot29/C2.json','0.8/0.3',('jm','km','zom')+tuple(f'sm{n}-{s}' for n in (100,400) for s in (1,2,3))),('Humanoid-GPT','../pilot29/C2h.json','0.25/0',('jh','kh','zoh')+tuple(f'sh{n}-{s}' for n in (100,400) for s in (1,2,3)))):
    L=lambda f:{k[:-len('~'+fb)]:v for k,v in json.load(open(f)).items() if k.endswith('~'+fb)}; R=L(ref); o=next(k for k in R if k.startswith('ref@30')); lg=lambda v:np.log(np.array(v['glob'])); a=lg(R[o]); af=100*np.array(R[o]['fall']); C=np.stack([lg(R[k]) for k in CEM]); print('==',t,'ours',round(float(np.exp(a.mean())),2),'steps search needs',round(need(a.mean(),C.mean(1))))
    for f in off:
        if not os.path.exists(f+'.json'): continue
        for k,v in L(f+'.json').items():
            b=lg(v); d=b-a; nd=need(b.mean(),C.mean(1)); nb=[need(b[i].mean(),C[:,i].mean(1)) for i in IX]; qd=np.exp([np.quantile([d[i].mean() for i in IX],p) for p in (.05,.95)]); bf=100*np.array(v['fall']); df=[(bf-af)[i].mean() for i in IX]; st=v['steps']/(40*75)
            print(f'{f:7s} {k:18s} steps {st:5.0f} glob {np.exp(b.mean()):6.2f} loc {np.exp(np.log(v["loc"]).mean()):.2f} falls {bf.mean():5.2f} | to ours {np.exp(d.mean()):.3f} [{qd[0]:.3f},{qd[1]:.3f}] falls {(bf-af).mean():+.2f} [{np.quantile(df,.05):+.2f},{np.quantile(df,.95):+.2f}] | search needs {nd:.0f} [{np.quantile(nb,.05):.0f},{np.quantile(nb,.95):.0f}] steps')
