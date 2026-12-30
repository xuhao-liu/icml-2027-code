import json,numpy as np,sys
o={}
for x,f in (('','xfig.json'),('_h','xfig_h.json')):
    try: z=json.load(open(f))
    except Exception: continue
    r=z['rows']; m=lambda k:np.median(np.array([a[k] for a in r]),0); rk=m('rk'); N=np.arange(1,len(rk)+1)*40; s=[i for i in range(len(rk)) if i<8 or i%8==7]; o[x]=dict(R0=round(float(m('R0')),1),n=r[0]['n'],m=len(r),q=z['QS'],scored=[round(float(v),4) for v in m('sc')],tail=[round(float(v),4) for v in m('tail')],N=[1]+N[s].tolist(),ranked=[1]+[round(float(rk[i]),4) for i in s])
print('XFSTART'+json.dumps(o,separators=(',',':'))+'XFEND')
