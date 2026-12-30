import sys,io,contextlib,numpy as np
for x in ('','_h'):
    sys.argv=['x',x]; g={}
    with contextlib.redirect_stdout(io.StringIO()): exec(open('verdict3.py').read(),g)
    R=g['R']; h=R['unedited']['fall']>.5
    for k in ('unedited','Ours-7','Ours-20','Ours-50','window search','TTCO','whole-motion search','second version 50'): f=100*R[k]['fall']; print(x,k,'on the 5',round(f[h].mean(),1) if h.any() else '-','on the others',round(f[~h].mean(),2),'worst others',np.sort(f[~h])[-3:].round(1))
