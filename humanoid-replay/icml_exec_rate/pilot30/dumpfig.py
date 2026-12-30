"""numbers for the two main figures, as json"""
import sys,glob,torch,numpy as np,json,io,contextlib
out={}
for t,px,al in (('HoloMotion','../pilot29/S',None),('Humanoid-GPT','../pilot29/Sh','Rhc')):
    for nm,p in ((t,px),(t+' cal',al)):
        if not p: continue
        sys.argv=['x',p]; e={}
        with contextlib.redirect_stdout(io.StringIO()): exec(open('../pilot29/anS.py').read().split("C=cells(")[0],e); C=e['cells'](np.arange(len(e['J'])))
        W=[np.flatnonzero(e['who']==i) for i in range(16)]; r=np.random.default_rng(0); B=np.array([e['cells'](np.concatenate([W[i] for i in r.integers(0,16,16)]))[:,0] for _ in range(300)])
        out[nm]=dict(meas=C[:,0].round(3).tolist(),fore=C[:,1].round(3).tolist(),lo=np.quantile(B,.05,axis=0).round(3).tolist(),hi=np.quantile(B,.95,axis=0).round(3).tolist())
print(json.dumps(out))
