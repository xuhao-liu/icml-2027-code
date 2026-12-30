"""which mismatch structure (mm, ps) forecasts the design clips best? measured files PRE_xx.pt, grid forecasts GPRE_xx_forecast.pt. usage: gs.py PRE GPRE"""
import sys,glob,torch,numpy as np
A_=sys.argv; sys.argv=['x',A_[1]]; import io,contextlib
with contextlib.redirect_stdout(io.StringIO()):
    exec(open('ans.py').read().split("J=cat(")[0])
n=len(F); G=[torch.load(f'{A_[2]}_{i:02d}_forecast.pt',weights_only=False) for i in range(n)]; g2=lambda f,m:torch.cat([f(a)[o].float() for a,o in zip(G,m)]).numpy(); o2=[o&a['ok'] for o,a in zip(ok,F)]
print('start cost agrees',max(float((a['J0']-b['J0']).abs().max()/a['J0'].max()) for a,b in zip(F,G)),'same windows',all(bool((a['ok']==b['ok']).all()) for a,b in zip(F,G)))
nT=len(F[0]['TAU']); nL=len(F[0]['LV']); ST=cat(lambda a:a['step2'],ok).mean(); M=[nst(cat(lambda a:a['meas2'][q],ok).mean(0),ST) for q in range(nT)]; S1=cat(lambda a:a['step'],o2).mean(0); M1=[nst(cat(lambda a:a['meas'][q],o2).mean(0),S1[q]) for q in range(nL)]; print('measured shapes',np.round(M,2),'subspaces',np.round(M1,2))
for k in G[0]['GF']:
    FT=g2(lambda a:a['GF'][k]['step2'],ok).mean(); P=[nst(g2(lambda a:a['GF'][k]['fore2'][q],ok).mean(0),FT) for q in range(nT)]; F1=g2(lambda a:a['GF'][k]['step'],o2).mean(0); P1=[nst(g2(lambda a:a['GF'][k]['fore'][q],o2).mean(0),F1[q]) for q in range(nL)]; d=lambda x:np.array(x)-np.mean(x); print(f'mm {k[0]:.2f} ps {k[1]:.1f} | shapes',np.round(P,2),f'error {np.abs(np.array(P)-M).mean():.2f}, centred {np.abs(d(P)-d(M)).mean():.2f} | subspaces',np.round(P1,2),f'error {np.abs(np.array(P1)-M1).mean():.2f} centred {np.abs(d(P1)-d(M1)).mean():.2f} | step cost forecast/measured {FT/ST:.2f}')
