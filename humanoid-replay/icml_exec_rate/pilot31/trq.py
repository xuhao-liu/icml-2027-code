import json,numpy as np
o={}
for x,f in (('','b2_trace.txt'),('_h','b2_trace_h.txt')):
    z=json.load(open(f)); o[x]={}
    for k in ('none','ours'):
        e=np.array(z[k]['e']); of=np.linalg.norm(np.array(z[k]['off']),axis=-1); print(x,k,e.shape,of.shape,np.exp(np.log(np.array(z[k]['g'])).mean()),'offset cm at .',[round(100*float(np.median(of,0)[i]),1) for i in (2,10,20,30,40,-1)])
        o[x][k]=[[round(float(v),1) for v in np.quantile(e,q,0)] for q in (.25,.5,.75)]
print('TRSTART'+json.dumps(o,separators=(',',':'))+'TREND')
