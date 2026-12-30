"""offline cost against saved simulator steps, on the 40 LAFAN1 clips of C2 (after the fact). usage: econ.py h|m
break-even clips = offline steps / (75 windows x (steps the checked search needs for the same error - 940)); bootstrap over source files, then clips, one-sided 95%"""
import sys,json,re,os,numpy as np
t=sys.argv[1]; fb={'h':'0.25/0','m':'0.8/0.3'}[t]; S='../pilot29/'; R={k[:-len('~'+fb)]:v for k,v in json.load(open(S+('C2h' if t=='h' else 'C2')+'.json')).items() if k.endswith(fb)}; o='ref@30|2|5|4|.2'; full={'h':145402,'m':246656}[t]
A={'none':R['none'],'ours, full network':R[o]}; off={'ours, full network':full*842}
for n in (20,100,400,1600):
    f=f'k{t}_{n}.json'
    if os.path.exists(f'k{t}_{n}.done'): A[f'constant, {n} windows']=json.load(open(f))[o+'~'+fb]; off[f'constant, {n} windows']=n*842
for n in (6400,25600):
    f=f'n{t}_{n}.json'
    if os.path.exists(f'n{t}_{n}.done'): A[f'network, {n} windows']=json.load(open(f))[o+'~'+fb]; off[f'network, {n} windows']=n*842
for p in ('raw','raws','z'):
    if os.path.exists(f'{p}{t}.json'): A.update({(k if k[:4]=='ref@' else 'no final stage: '+k)[:-len('~'+fb)]:v for k,v in json.load(open(f'{p}{t}.json')).items()})
bs=['ref@cem:1,16','ref@cem:4,8','ref@cem:4,18','ref@cem:4,40','ref@cem:8,40']; m=len(R['none']['glob']); W=75
z=np.load('/home/user8/borderline_run_storage/lafan_g1_20261227/lafB.npz'); n=z['n']; s0=np.cumsum(n)-n; q=z['q']; T=1500; O=np.array([i for i in np.flatnonzero(n>=T+5) if np.abs(2*(q[s0[i]:s0[i]+T,3]*q[s0[i]:s0[i]+T,5]-q[s0[i]:s0[i]+T,4]*q[s0[i]:s0[i]+T,6])).max()<np.sin(np.pi/3)]); np.random.default_rng(11).shuffle(O); O=O[:m]; fl=np.array([re.sub(r'[#:_/]*\d+$','',str(x)) for x in z['name'][O]]) if len(set(z['name'][O]))==m else np.array([str(x) for x in z['name'][O]]); U,g=np.unique(fl,return_inverse=True)
r=np.random.default_rng(0); G=[np.flatnonzero(g==i) for i in range(len(U))]; IX=[np.concatenate([G[i][r.integers(0,len(G[i]),len(G[i]))] for i in r.integers(0,len(U),len(U))]) for _ in range(3000)]
b=np.log([R[k]['steps']/(m*W) for k in bs]); Y=np.stack([np.log(R[k]['glob']) for k in bs])
def eq(y,i):
    c=np.minimum.accumulate(Y[:,i].mean(1)); t=y[i].mean()
    if t>=c[0]: return np.exp(b[0])
    for j in range(4):
        if c[j]>=t>=c[j+1] and c[j]>c[j+1]: return float(np.exp(b[j]+(b[j+1]-b[j])*(c[j]-t)/(c[j]-c[j+1])))
    return np.exp(b[-1])
base=np.log(np.array(A['ours, full network']['glob']))
print('files',len(U))
for k,v in A.items():
    y=np.log(np.array(v['glob'])); d=y-base; B=np.exp([d[i].mean() for i in IX]); l=f"{k:36s} global {np.exp(y.mean()):6.2f} | / ours {np.exp(d.mean()):.3f} [{np.quantile(B,.05):.3f},{np.quantile(B,.95):.3f}] | local {np.exp(np.log(v['loc']).mean()):5.2f} | falls {100*np.mean(v['fall']):5.2f}%"
    if k in off: e=eq(y,np.arange(m)); E=[eq(y,i) for i in IX]; be=lambda x:off[k]/(W*max(x-940,1e-9)); l+=f" | search steps for this error {e:6.0f} [{np.quantile(E,.05):.0f},{np.quantile(E,.95):.0f}] | offline {off[k]/1e6:8.3f}M steps | break-even clips {be(e):.1f} [{be(np.quantile(E,.95)):.1f},{be(np.quantile(E,.05)):.1f}]"
    print(l)
