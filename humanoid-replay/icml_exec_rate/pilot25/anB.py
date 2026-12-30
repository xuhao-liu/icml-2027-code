"""ratios of per-clip errors for whole commands. usage: anB.py feedback(e.g. .25/0) file.json[,file.json...] (later files add rows; the first occurrence of a key counts)"""
import sys,json,numpy as np
fb=sys.argv[1]; R={}
for f in sys.argv[2].split(','):
    for k,v in json.load(open(f)).items(): R.setdefault(k,v)
def key(a,b=None):
    c=[k for k in R if a in k.replace('_','|').replace('-',',') and k.endswith('~'+(b or fb)) and not (('mean@' in k or 'shuf@' in k) and '@' not in a)]; return c[0] if c else None
ARM=dict(none='none',ours='30|2|5|4|.2',mean='mean@30|2|5|4|.2',shuf='shuf@30|2|5|4|.2',cem_s='cem:4,18',cem_f='cem:8,40',ttco='seq:4,80,40,20')
m=len(R[key('none')]['glob']); ix=np.random.default_rng(0).integers(0,m,(10000,m)); V={}
for n,a in ARM.items():
    for t,b in (('on',fb),('off','0/0')):
        k=key(a,b)
        if k: v=R[k]; V[n,t]=dict(glob=np.array(v['glob']),loc=np.array(v['loc']),fall=np.array(v['fall']),t=v['t'],steps=v['steps']); d=V[n,t]; print(f"{n:6s} feedback {t:3s} | global mean {d['glob'].mean():6.2f} geometric {np.exp(np.log(d['glob']).mean()):6.2f} | local {d['loc'].mean():5.2f} | falls {100*d['fall'].mean():.2f}% | search s per clip {d['t']/m:.2f}")
def ratio(a,b,q,t='on'):
    if (a,t) not in V or (b,t) not in V: return None
    x=np.log(V[a,t][q])-np.log(V[b,t][q]); g=np.exp(x[ix].mean(1)); am=V[a,t][q]; bm=V[b,t][q]; h=am[ix].mean(1)/bm[ix].mean(1)
    return np.exp(x.mean()),np.quantile(g,.05),np.quantile(g,.95),am.mean()/bm.mean(),np.quantile(h,.95),(x<0).mean()
OUT={}
for b in ('none','cem_s','cem_f','ttco','mean','shuf'):
    for q in ('glob','loc'):
        r=ratio('ours',b,q)
        if r: OUT[b,q]=r; print(f"ours / {b:6s} {q:4s} geometric {r[0]:.3f} one-sided 95% [{r[1]:.3f}, {r[2]:.3f}] | ratio of means {r[3]:.3f} upper {r[4]:.3f} | better on {100*r[5]:.0f}% of clips")
r=ratio('ours','none','glob','off')
if r: print('without feedback: ours / none glob geometric %.3f [%.3f, %.3f]'%r[:3])
def rule(n,ok,txt): print(f"{n} {'PASS' if ok else 'FAIL'} {txt}")
O=OUT
if ('ttco','glob') in O and ('cem_f','glob') in O and ('cem_s','glob') in O:
    rule('B1',O['none','glob'][2]<.80 and O['none','loc'][2]<1,'against the best feedback alone: global upper < .80 and local upper < 1')
    rule('B2',O['ttco','glob'][2]<1.10 and O['ttco','loc'][2]<1.20,'against sequential search (TTCO, 20.7 times the steps) with the same feedback: global upper < 1.10, local upper < 1.20')
    rule('B3',O['cem_f','glob'][2]<1.25 and O['cem_f','loc'][2]<1.15,'against parallel search with 20.6 times the steps: global upper < 1.25, local upper < 1.15')
    rule('B4',O['cem_s','glob'][2]<1 and O['cem_s','loc'][2]<1,'against the best parallel search near its budget (4.6 times the steps): both upper < 1')
    rule('B5',O['mean','glob'][2]<1,'against the same method with one response for all windows: global upper < 1')
    df=100*(V['ours','on']['fall'].mean()-min(V['cem_f','on']['fall'].mean(),V['ttco','on']['fall'].mean())); rule('B6',df<=1,f'falls at most 1 point more than the better search ({df:+.2f})')
