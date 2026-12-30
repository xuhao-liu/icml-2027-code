import sys,json,io,contextlib,numpy as np
out={}
for t,p in (('HoloMotion','S'),('Humanoid-GPT','Sh')):
    sys.argv=['x',p]; e={}
    with contextlib.redirect_stdout(io.StringIO()): exec(open('anS.py').read().split("C=cells(")[0],e)
    k=8; out[t]=dict(step=round(float(e['ST'][:,1].mean()),4),meas={str(a):e['ME'][(k,a)].mean(0).round(4).tolist() for a in (-1.,0.,1.)},fore={str(a):e['FO'][(k,a)].mean(0).round(4).tolist() for a in (-1.,0.,1.)})
print(json.dumps(out))
