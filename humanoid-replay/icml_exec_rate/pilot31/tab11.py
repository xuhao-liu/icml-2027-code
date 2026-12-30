"""runs made after the third test and its referees: ablations at 50 replays (Humanoid-GPT), networks from scratch (s0) and without HumanTracker (al), editors that read a part of the errors (R*). prints means over seeds: global, local, falls, fragile commands (spread over 50 cm)"""
import json,os,numpy as np
def load(f): return json.load(open(f+'.json')) if os.path.exists(f+'.json') else {}
g=lambda v:float(np.exp(np.log(np.array(v['glob'])).mean())); l=lambda v:float(np.exp(np.log(np.array(v['loc'])).mean())); f_=lambda v:100*float(np.mean(v['fall']))
def fr(v,u): a=np.array(v['rep'],float)[:,:16]; b=np.array(u['rep'],float)[:,:16]; return int(((np.ptp(a,1)>50)&~(np.ptp(b,1)>50)).sum())
def row(n,vs,u):
    vs=[v for v in vs if v]; 
    if vs: print(f"{n:34s} n={len(vs)} g {np.mean([g(v) for v in vs]):6.2f} l {np.mean([l(v) for v in vs]):5.2f} f {np.mean([f_(v) for v in vs]):5.2f} frag {np.mean([fr(v,u) for v in vs]):4.1f}   seeds {[round(g(v),2) for v in vs]} f {[round(f_(v),2) for v in vs]} frag {[fr(v,u) for v in vs]}")
for x in ('','_h'):
    print('==',x or 'H'); u=load('b3_Hs100'+x)['none']; S=(100,201,202)
    def pick(fn,s,end): return [next((v for k,v in load(fn.format(q)+x).items() if k.startswith(s) and k.endswith(end)),None) for q in S]
    for s,nm in (('24 1 2','50'),('9 1 2','20')):
        row('full '+nm,pick('b3_Hs{}',s,''),u)
        for t in ('s0','al'): row(t+' '+nm,pick('b3y_'+t+'{}',s,''),u)
        for t in ('Rall','Roff'):
            for e in ('upd=0','upd=3'): row(f'{t} {e} {nm}',[next((v for k,v in load('b3y_'+t+x).items() if k.startswith(s) and k.endswith(e)),None)],u)
    for t,e in (('a','ab=js'),('a','ab=rf'),('b','ab=kp'),('b','ab=lam')): row('50 '+e,pick('b3y_abl'+t+'{}','24 1 2',e),u)
    row('100',[next((v for k,v in load('b3x_H100'+x).items()),None)],u)
    for k,v in load('b3x_Hws'+x).items():
        if 'rep' in v: row('ws 8x160 '+k[:12],[v],u)