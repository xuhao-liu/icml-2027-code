"""python3 sumj.py file.json ... : geo error, local, falls, difference of falls to the unedited command, by configuration"""
import json,sys,math
for f in sys.argv[1:]:
    d=json.load(open(f))
    for k,v in d.items():
        g=lambda q:math.exp(sum(map(math.log,v[q]))/len(v[q])); print(f"{f:16s} {k.replace('mb=1,irl=1,wg=3,','').replace('r=.5,upd=3,','')[:80]:80s} {g('glob'):6.2f} {g('loc'):5.2f} falls {100*sum(v['fall'])/len(v['fall']):5.2f} sd>25cm {sum(x>625 for x in v['var'])} st {v['steps']/len(v['glob'])/75:.0f}")
