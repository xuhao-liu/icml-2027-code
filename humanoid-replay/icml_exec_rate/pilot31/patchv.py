t=open('verdict3.py').read().rstrip('\n')
def r(a,b):
    global t
    assert t.count(a)==1,(t.count(a),a[:60]); t=t.replace(a,b)
r("    v=d[c[0]]; assert len(v['glob'])==n,(f,pre); return","    v=d[c[0]]; assert len(v['glob'])==n,(f,pre)\n    if 'rep' in v: a=np.array(v['rep'],float); assert a.shape==(n,64),a.shape; v['spr']=np.ptp(a[:,:16],1)   # spread over the first 16 judging replays, as in the second test\n    return")
r("|({'spr':np.max([a['spr'] for a in r],0)} if all('spr' in a for a in r) else {})","|({'spr':[a['spr'] for a in r]} if all('spr' in a for a in r) else {})")
i=t.index("frag=lambda k:"); j=t.index("\n",i)
t=t[:i]+"frag=lambda k:round(float(np.mean([((s>50)&~(R['unedited']['spr']>50)).sum() for s in np.atleast_2d(np.array(R[k]['spr']))])),2) if 'spr' in R[k] and 'spr' in R['unedited'] else None   # mean over seeds"+t[j:]
r("spr = range of the global error over the judging replays (cm); has to be written by the judge.","rep = global error of the 64 judging replays (cm), written by the judge of edit7.")
open('verdict3.py','w').write(t)
