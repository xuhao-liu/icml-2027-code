import numpy as np
z=np.load('mem.npz'); x,nm,nt,f=z['x'],z['nm'],z['nt'],z['f']; f0=f[:,300:].mean(); print('segments',x.shape,'late floor cm',100*f0**.5); R=x.shape[1]
print('excess energy / late floor by time (rows) and times BOTH feet re-planted (cols 0,1,2,3-4,5+); [segments]')
for lo,hi in ((0,5),(25,50),(50,100),(100,150),(150,200),(200,300),(300,450),(450,600)):
    row=[]
    for a,b in ((0,0),(1,1),(2,2),(3,4),(5,999)):
        w=(nm>=a)&(nm<=b); w[:,:lo]=False; w[:,hi:]=False; row.append(f'{x[w].mean()/f0:6.2f} [{w.any(1).sum():4d}]' if w.any() else '   -         ')
    print(f'{lo*.02:4.1f}-{hi*.02:4.1f}s','  '.join(row))
t=np.broadcast_to(np.arange(R)*.02,x.shape); w=t>.5; cell={}
def binfit(*c):
    # explained variance of segment-mean-free energy by a saturated model on binned covariates
    k=np.zeros(w.sum(),int)
    for a in c: k=k*50+a[w].astype(int)
    y=np.log(np.maximum(x[w],.02*f0)); u,i=np.unique(k,return_inverse=True); m=np.bincount(i,y)/np.bincount(i); return 1-((y-m[i])**2).mean()/y.var()
print('share of log-excess variance explained: seconds',round(binfit(t*2),3),'both-feet replants',round(binfit(np.minimum(nm,12)),3),'touchdowns',round(binfit(np.minimum(nt,24)),3),'seconds+replants',round(binfit(t*2,np.minimum(nm,12)),3))
