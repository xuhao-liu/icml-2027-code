"""all numbers that use the cost of the searches, with nominal step counts (no padding of simulator batches): steps parallel search needs for a given global error, 90% interval over files then clips, factor to 940, break-even clips"""
import json,re,sys,numpy as np
z=np.load('../lafB.npz') if 0 else np.load(sys.argv[1]); n=z['n']; s0=np.cumsum(n)-n; q=z['q']; T=1500; O=np.array([i for i in np.flatnonzero(n>=T+5) if np.abs(2*(q[s0[i]:s0[i]+T,3]*q[s0[i]:s0[i]+T,5]-q[s0[i]:s0[i]+T,4]*q[s0[i]:s0[i]+T,6])).max()<np.sin(np.pi/3)]); np.random.default_rng(11).shuffle(O); O=O[:40]; fl=np.array([str(x) for x in z['name'][O]]); fl=np.array([re.sub(r'[#:_/]*\d+$','',x) for x in fl]) if len(set(fl))==40 else fl; U,g=np.unique(fl,return_inverse=True); r=np.random.default_rng(0); G=[np.flatnonzero(g==i) for i in range(len(U))]; IX=[np.concatenate([G[i][r.integers(0,len(G[i]),len(G[i]))] for i in r.integers(0,len(U),len(U))]) for _ in range(5000)]; al=np.arange(40); print('files',len(U))
bs=['ref@cem:1,16','ref@cem:4,8','ref@cem:4,18','ref@cem:4,40','ref@cem:8,40']; NOM=[960,1600,3200,6720,13120]; PAD=[992,1984,3344,6720,13120]
for tr,f0,suf in (('HoloMotion','../pilot29/C2.json','~0.8/0.3'),('Humanoid-GPT','../pilot29/C2h.json','~0.25/0')):
    C={k[:-len(suf)]:v for k,v in json.load(open(f0)).items() if k.endswith(suf)}; Y=np.stack([np.log(C[k]['glob']) for k in bs]); none=np.log(C['none']['glob'])
    def eq(y,i,B):
        c=np.minimum.accumulate(Y[:,i].mean(1)); t=y[i].mean(); b=np.log(B)
        if t>=c[0]: return float(B[0])
        for j in range(4):
            if c[j]>=t>=c[j+1] and c[j]>c[j+1]: return float(np.exp(b[j]+(b[j+1]-b[j])*(c[j]-t)/(c[j]-c[j+1])))
        return float(B[-1])
    H=tr!='HoloMotion'; print('==',tr)
    L=[('ours',f0,'ref@30|2|5|4|.2',173.0e6 if H else 268.8e6)]+[(f'repeat {i}',f"rep{'h' if H else 'm'}{i}.json",'ref@30|2|5|4|.2',0) for i in(1,2,3)]
    for f in (['jh.json','zh.json','zoh.json','th.json','kh.json','tinf.json'] if H else ['jm.json','zm.json','zom.json','tm.json','km.json','tinf.json']): L+=[(f+' '+k[:-len(suf)],f,k[:-len(suf)],0) for k in json.load(open(f)) if k.endswith(suf) and k[:3]=='ref']
    s=1024 if H else 985
    L+=[(f'const 100-{i}',(f'sh100-{i}.json' if i else 'kh_100.json') if H else f'm0_100-{i}.json','ref@30|2|5|4|.2',100*s) for i in range(4)]+[(f'const 400-{i}',(f'sh400-{i}.json' if i else 'kh_400.json') if H else f'm0_400-{i}.json','ref@30|2|5|4|.2',400*s) for i in range(4)]+[('const 1600','kh_1600.json' if H else 'm0_1600-0.json','ref@30|2|5|4|.2',1600*s),('net 6400','nh_6400.json' if H else 'nm_6400.json','ref@30|2|5|4|.2',6.54e6 if H else 25.46e6),('net 25600','nh_25600.json' if H else 'nm_25600.json','ref@30|2|5|4|.2',26.1e6 if H else 44.4e6)]
    if not H: L+=[('net 6400 without matrix','nm_6400.json','ref@30|2|5|4|.2',25.46e6-19.152e6),('net 25600 without matrix','nm_25600.json','ref@30|2|5|4|.2',44.4e6-19.152e6)]
    for nm,f,k,off in L:
        d=json.load(open(f)); v=d.get(k+suf) or next((d[x] for x in d if x.startswith(k)),None)
        if v is None or len(v['glob'])!=40: print(nm,'missing',list(d)[:2]); continue
        y=np.log(v['glob']); a=eq(y,al,NOM); p=eq(y,al,PAD); B=np.quantile([eq(y,i,NOM) for i in IX],(.05,.95)) if off==0 or nm=='ours' else (0,0)
        print(f"{nm:44s} {np.exp(y.mean()):6.2f} own {v['steps']/3000:6.0f} | nominal {a:6.0f} [{B[0]:.0f}, {B[1]:.0f}] /940 = {a/940:.2f} | padded {p:6.0f}"+(f" | break-even nominal {off/(75*(a-940)):.2f} padded {off/(75*(p-940)):.2f}" if off else ''))
