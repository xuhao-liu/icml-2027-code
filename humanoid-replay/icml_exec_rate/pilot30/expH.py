import sys,json,io,contextlib
src=open('anH.py').read(); exec(src)
q=lambda k:np.quantile(np.stack([C[k][i].mean(0) for i in IX]),(.05,.95),axis=0); json.dump(dict(step=float(G.mean()),stepci=list(np.quantile([G[i].mean() for i in IX],(.05,.95))),**{k:dict(m=C[k].mean(0).tolist(),lo=q(k)[0].tolist(),hi=q(k)[1].tolist()) for k in ('own_with','own_against','m_with','m_against','ww','wa','aw','aa')}),open(sys.argv[1]+'_curves.json','w'))
