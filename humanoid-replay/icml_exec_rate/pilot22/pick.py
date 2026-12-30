"""post-hoc (not frozen): choose the proposal shape by forecast. regret of the picked shape against the best shape, by N"""
import sys,glob,torch,numpy as np; sys.path.insert(0,'.'); from riv import order
for pre in ('F1','F1h'):
    FS=sorted(glob.glob(pre+'_*_forecast.pt')); PR=['usual','half','matched','legs','constant']; M=[];F={k:[] for k in ('model','free','two','curve')}
    for f in FS:
        a=torch.load(f); b=torch.load(f.replace('forecast','measured')); k=a['J0']<.1; Ns=a['Ns']; M.append(torch.stack([order(b['Y'][p][k].double(),Ns) for p in PR]))
        for n in F: F[n].append(torch.stack([a['F'][p][n][k].double() for p in PR]))
    print(pre,'N',Ns); m=torch.cat(M,1); pool=m.mean(1); print(' measured by shape, cm^2'); [print(f'  {p:9s}',' '.join(f'{1e4*v:6.1f}' for v in pool[i].tolist())) for i,p in enumerate(PR)]
    print('  best shape for all windows',[PR[i] for i in pool.argmin(0).tolist()])
    for n in F:
        q=torch.cat(F[n],1); i=q.mean(1).argmin(0); r=pool[i,range(len(Ns))]; w=torch.gather(m,0,q.argmin(0)[None])[0].mean(0); print(f'  {n:6s} one shape by forecast: picks',[PR[j][:4] for j in i.tolist()],'regret %',' '.join(f'{100*float(v):.1f}' for v in (r/pool.min(0).values-1)),'| shape per window by forecast, cost against best single shape %',' '.join(f'{100*float(v):+.1f}' for v in (w/pool.min(0).values-1)))
    print('  oracle shape per window %',' '.join(f'{100*float(v):+.1f}' for v in (m.min(0).values.mean(0)/pool.min(0).values-1)))
