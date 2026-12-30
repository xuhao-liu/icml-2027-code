import glob,csv,os,numpy as np
H=os.path.dirname(os.path.abspath(__file__)); R=[r for f in sorted(glob.glob(H+'/r/R*.csv')) for r in csv.reader(open(f))]; X=np.array([[float(x) for x in r[5:]] for r in R]); sn=np.array([r[3] for r in R]); r2,m1,T1,m2,T2,law,tm=X[:,0],X[:,1],X[:,2:7],X[:,7],X[:,8:13],X[:,13:18],X[:,18:23]
O={tuple(r[:5]):float(r[13]) for f in glob.glob(H+'/../bbob/T*_?.csv') for r in csv.reader(open(f))}; print('rows',len(R),'same reference as the test: max relative difference %.1e'%max(abs(O[tuple(r[:5])]-t)/abs(t) for r,t in zip(R,T1[:,2])))
g1,g2=m1[:,None]-T1,m2[:,None]-T2; L=lambda a,b:np.abs(np.log(np.maximum(a/b,1e-2))); hi=(sn!='iso')&(r2>=.95); lo=(sn!='iso')&(r2<.95)
for n,m in(('R2>=.95',hi),('R2<.95',lo)):
    for J,j in((10,2),(17,4)): e=L(g1,g2)[m,j]; print(n,'2^%d repeat of the reference: median %.4f 90%% %.4f | law first ref %.3f, second ref %.3f | three moments first %.3f second %.3f'%(J,np.median(e),np.quantile(e,.9),*[np.median(L(m1[:,None]-f,g)[m,j]) for f in(law,tm) for g in(g1,g2)]),'| law closer than three moments %.3f'%(L(m1[:,None]-law,g1)<L(m1[:,None]-tm,g1))[m,j].mean())
