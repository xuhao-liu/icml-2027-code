import numpy as np,glob,csv
O=np.concatenate([np.load(f) for f in sorted(glob.glob('posthoc/censor_[0-9].npy'))+sorted(glob.glob('posthoc/x/c36_*.npy'))]); T,law,bd,ga,sl,tr=O[:,5],O[:,6],O[:,7],O[:,8],O[:,9],O[:,10]
seen=np.isfinite(T); print('settings',len(O),'reached',seen.sum(),'target above mean cost',(tr==1).sum())
c=[r for i in range(6) for r in csv.reader(open(f'inverse/test_{i}.csv'))]; x=np.sort([float(r[9]) for r in c]); y=np.sort(law[seen]); print('rebuild max |law diff|',np.abs(x-y).max() if len(x)==len(y) else (len(x),len(y)))
m=~seen&(tr==0); print('not reached in 2^15',m.sum(),'of these no finite N',np.isinf(law[m]).sum())
for n,v in(('law',law),('bound',bd),('gauss',ga),('slope',sl)): print(n,'unreached: predicted >15',(v[m]>15).mean().round(4),'min',v[m].min().round(2),'| reached: predicted <=15',(v[seen]<=15).mean().round(4))
f=O[:,4]
for q in(.05,.1,.2,.4,.7,1.): z=(f==q); print('step fraction',q,'n',z.sum(),'reached',seen[z].mean().round(3),'median law bits',np.median(law[z]).round(1),'over 40 bits',(law[z]>40).mean().round(3))
