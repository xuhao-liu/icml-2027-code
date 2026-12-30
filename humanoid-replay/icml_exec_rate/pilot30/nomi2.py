"""steps that the best of all parallel searches needs for a given global error: every variant is interpolated (log-log) between its own budgets, then the smallest number of steps over the variants. nominal steps. usage: nomi2.py lafB.npz"""
import json,re,sys,os,numpy as np
z=np.load(sys.argv[1]); n=z['n']; s0=np.cumsum(n)-n; q=z['q']; T=1500; O=np.array([i for i in np.flatnonzero(n>=T+5) if np.abs(2*(q[s0[i]:s0[i]+T,3]*q[s0[i]:s0[i]+T,5]-q[s0[i]:s0[i]+T,4]*q[s0[i]:s0[i]+T,6])).max()<np.sin(np.pi/3)]); np.random.default_rng(11).shuffle(O); O=O[:40]; fl=np.array([str(x) for x in z['name'][O]]); fl=np.array([re.sub(r'[#:_/]*\d+$','',x) for x in fl]) if len(set(fl))==40 else fl; U,g=np.unique(fl,return_inverse=True); r=np.random.default_rng(0); G=[np.flatnonzero(g==i) for i in range(len(U))]; IX=[np.concatenate([G[i][r.integers(0,len(G[i]),len(G[i]))] for i in r.integers(0,len(U),len(U))]) for _ in range(5000)]; al=np.arange(40)
nom=lambda p,N:40*p*N+320; nomr=lambda p,N:120+40*p*N+20*(p-1)+320
gm=lambda v:np.exp(np.log(v).mean())
for tr,f0,suf,h in (('HoloMotion','../pilot29/C2.json','~0.8/0.3',''),('Humanoid-GPT','../pilot29/C2h.json','~0.25/0','h')):
    D=json.load(open(f0)); [D.update(json.load(open(f))) for f in (f'icF{h}.json',f'icG{h}.json') if os.path.exists(f)]; V={}
    for k,v in D.items():
        k=k[:-len(suf)]
        if k.startswith('ref@cem:'): p,N=map(int,k[8:].split(',')); V.setdefault('original',[]).append((nom(p,N),(p,N),v))
        elif k.startswith('ref@cemS:'): p,N,s=k[9:].split(','); V.setdefault('scale '+s,[]).append((nom(int(p),int(N)),(int(p),int(N)),v))
        elif k.startswith('ref@icem:'): p,N,nd,s,ta=k[9:].split(','); V.setdefault(f'dirs {nd} scale {s}',[]).append((nomr(int(p),int(N)),(int(p),int(N)),v))
    print('==',tr); o=np.log(D['ref@30|2|5|4|.2'+suf]['glob'])
    for a in V:
        V[a].sort(key=lambda t:t[0])
        for st,pn,v in V[a]: x=o-np.log(v['glob']); b=[x[i].mean() for i in IX]; print(f"{a:24s} {pn[0]}x{pn[1]:<3d} steps {st:6d} counted {v['steps']/3000:6.0f} global {gm(v['glob']):6.2f} local {gm(v['loc']):5.2f} falls {100*np.mean(v['fall']):4.1f} | ours/this {np.exp(x.mean()):.3f} [{np.exp(np.quantile(b,.05)):.3f}, {np.exp(np.quantile(b,.95)):.3f}]")
    def eq1(Y,B,t):
        c=np.minimum.accumulate(Y); b=np.log(B)
        if t>=c[0]: return float(B[0])
        for j in range(len(c)-1):
            if c[j]>=t>=c[j+1] and c[j]>c[j+1]: return float(np.exp(b[j]+(b[j+1]-b[j])*(c[j]-t)/(c[j]-c[j+1])))
        return np.inf
    X={a:(np.stack([np.log(v['glob']) for _,_,v in V[a]]),[s for s,_,_ in V[a]]) for a in V}
    def env(y,i,vs=None): return {a:eq1(X[a][0][:,i].mean(1),X[a][1],y[i].mean()) for a in X}
    H=h=='h'; s=1024 if H else 985
    L=[('ours',f0,'ref@30|2|5|4|.2',173.0e6 if H else 268.8e6)]+[(f'repeat {i}',f"rep{'h' if H else 'm'}{i}.json",'ref@30|2|5|4|.2',0) for i in(1,2,3)]+[('offset only','zoh.json' if H else 'zom.json','ref@jex:0,4',0),('scores joint 4',('jh.json' if H else 'jm.json'),'ref@jfd:4,4',0)]
    L+=[(f'const 100-{i}',(f'sh100-{i}.json' if i else 'kh_100.json') if H else f'm0_100-{i}.json','ref@30|2|5|4|.2',100*s) for i in range(4)]+[(f'const 400-{i}',(f'sh400-{i}.json' if i else 'kh_400.json') if H else f'm0_400-{i}.json','ref@30|2|5|4|.2',400*s) for i in range(4)]+[('const 1600','kh_1600.json' if H else 'm0_1600-0.json','ref@30|2|5|4|.2',1600*s),('net 6400','nh_6400.json' if H else 'nm_6400.json','ref@30|2|5|4|.2',6.54e6 if H else 25.46e6),('net 25600','nh_25600.json' if H else 'nm_25600.json','ref@30|2|5|4|.2',26.1e6 if H else 44.4e6)]
    if not H: L+=[('net 6400 without matrix','nm_6400.json','ref@30|2|5|4|.2',25.46e6-19.152e6),('net 25600 without matrix','nm_25600.json','ref@30|2|5|4|.2',44.4e6-19.152e6)]
    for nm,f,k,off in L:
        v=json.load(open(f))[k+suf]; y=np.log(v['glob']); e=env(y,al); a=min(e.values()); w=min(e,key=e.get); t=''
        if off==0 or nm=='ours': B=np.array([min(env(y,i).values()) for i in IX[:2000]]); t=f' [{np.quantile(B,.05):.0f}, {np.quantile(B,.95):.0f}]'
        print(f"{nm:26s} {np.exp(y.mean()):6.2f} | best search {a:6.0f}{t} = {a/940:.2f} x 940, by {w} | "+' '.join(f'{b}:{x:.0f}' for b,x in e.items())+(f' | break-even {off/(75*(a-940)):.2f}' if off else ''))
