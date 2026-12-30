"""verdict of test C, whole commands. usage: anC.py feedback(0.25/0 | 0.8/0.3) file.json"""
import sys,json,numpy as np
fb=sys.argv[1]; R={}
for f in sys.argv[2].split(','):
    for k,v in json.load(open(f)).items(): R.setdefault(k,v)
ARM=dict(none='none',ours='chk@30|2|5|4|.2',fast='chk@30|2|5|2|.2',mean='chk@mean@30|2|5|4|.2',cem_s='chk@cem:4,18',cem_f='chk@cem:8,40',ttco='chk@seq:4,80,40,20',ours_raw='30|2|5|4|.2',fast_raw='30|2|5|2|.2',mean_raw='mean@30|2|5|4|.2',cem_s_raw='cem:4,18',cem_f_raw='cem:8,40',ttco_raw='seq:4,80,40,20')
V={}; m=len(R['none~'+fb]['glob']); W=75; ix=np.random.default_rng(0).integers(0,m,(10000,m)); print('clips',m)
for n,a in ARM.items():
    for t,b in (('on',fb),('off','0/0')):
        k=a+'~'+b
        if k in R: v=R[k]; V[n,t]={q:np.array(v[q]) for q in ('glob','loc','fall')}; d=V[n,t]; print(f"{n:9s} feedback {t:3s} | global mean {d['glob'].mean():6.2f} geometric {np.exp(np.log(d['glob']).mean()):6.2f} median {np.median(d['glob']):6.2f} | local mean {d['loc'].mean():5.2f} geometric {np.exp(np.log(d['loc']).mean()):5.2f} | falls {100*d['fall'].mean():5.2f}% | robot-steps per window {v['steps']/(m*W):6.0f} | s per clip {v['t']/m:.2f}")
def ratio(a,b,q,t='on'):
    x=np.log(V[a,t][q])-np.log(V[b,t][q]); g=np.exp(x[ix].mean(1)); A,B=V[a,t][q],V[b,t][q]; h=A[ix].mean(1)/B[ix].mean(1); return np.exp(x.mean()),np.quantile(g,.05),np.quantile(g,.95),A.mean()/B.mean(),np.quantile(h,.95),(x<0).mean()
O={}
for a in ('ours','fast','ours_raw'):
    for b in ('none','cem_s','cem_f','ttco','mean','cem_f_raw','ttco_raw'):
        for q in ('glob','loc'):
            if (a,'on') in V and (b,'on') in V: r=O[a,b,q]=ratio(a,b,q); print(f"{a:8s} / {b:9s} {q:4s} geometric {r[0]:.3f} one-sided 95% [{r[1]:.3f}, {r[2]:.3f}] | ratio of means {r[3]:.3f} upper {r[4]:.3f} | better on {100*r[5]:.0f}% of clips")
def rule(n,ok,t): print(f"{n} {'PASS' if ok else 'FAIL'} {t}")
u=lambda b,q:O['ours',b,q][2]
if ('ours','ttco','glob') in O and ('ours','cem_f','glob') in O:
    rule('C1',u('none','glob')<.80 and u('none','loc')<1,'against feedback alone: global upper < .80, local upper < 1')
    rule('C2',u('ttco','glob')<1.15 and u('ttco','loc')<1.15,'against sequential search (TTCO): both upper < 1.15')
    rule('C3',u('cem_f','glob')<1.15 and u('cem_f','loc')<1.15,'against parallel search with 12800 steps: both upper < 1.15')
    rule('C4',u('cem_s','glob')<1 and u('cem_s','loc')<1,'against parallel search with 2880 steps: both upper < 1')
    df=100*(V['ours','on']['fall'].mean()-V['none','on']['fall'].mean()); rule('C5',df<=1,f'falls at most 1 point above the unedited reference with feedback ({df:+.2f})')
    rule('C6',u('mean','glob')<1,'against one response for all windows: global upper < 1')
