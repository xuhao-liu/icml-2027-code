import glob,os,numpy as np
H=os.path.dirname(os.path.abspath(__file__)); A=np.concatenate([np.load(f) for f in sorted(glob.glob(H+'/v/v_*.npy'))]); k,T,it,lF,law,bd,ga,sl=A[:,1],A[:,6],A[:,7],A[:,8],A[:,9],A[:,10],A[:,11],A[:,12]; q=lambda e:'median %.3f 95%% %.3f max %.3f'%(np.median(e),np.quantile(e,.95),e.max())
print('settings',len(A),'k',k.min(),k.max(),'counts',it.min().round(2),it.max().round(2)); d=T-it; print('measured minus integral:',q(np.abs(d)),'signed median %.4f'%np.median(d))
for a,b in((0,100),(300,500),(500,1000)): m=(k>a)&(k<=b); print(f'  k {a}-{b} n={m.sum()}',q(np.abs(d[m])),'law against integral',q(np.abs(law-it)[m]))
for a,b in((6,9),(9,12),(12,15.5)): m=(T>=a)&(T<b); print(f'  count 2^{a}-2^{b} n={m.sum()}',q(np.abs(d[m])))
for n,v in(('law',law),('law against measured',None),('bound',bd),('gauss',np.minimum(ga,60)),('slope',np.minimum(sl,60)),('1/F',-lF),('1/F minus gamma',-lF-np.euler_gamma/np.log(2))): print(n,q(np.abs(v-it)) if v is not None else q(np.abs(law-T)),'' if v is None else 'signed %.3f'%np.median(v-it))
