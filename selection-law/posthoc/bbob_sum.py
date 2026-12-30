"""After the test: black-box cells in detail. Truth and forecasts from bbob/T*.csv; posthoc/b/F*.csv adds fresh-sample R2, the curvature range of the fit along each proposal, and best-of-N of the fitted quadratic itself."""
import glob,os,csv,numpy as np
H=os.path.dirname(os.path.abspath(__file__)); rd=lambda g:[r for f in sorted(glob.glob(g)) for r in csv.reader(open(f))]
A=rd(H+'/../bbob/T*_?.csv'); F={tuple(r[:5]):np.array(r[5:],float) for r in rd(H+'/b/F*.csv')}; key=[tuple(r[:5]) for r in A]; miss=[k for k in key if k not in F]; print('rows',len(A),'refits',len(F),'missing',len(miss))
A=[r for r,k in zip(A,key) if k in F]; key=[tuple(r[:5]) for r in A]; X=np.array([[float(x) for x in r[5:]] for r in A]); Y=np.array([F[k] for k in key]); sn=np.array([k[3] for k in key]); fid=np.array([int(k[0]) for k in key])
r2,mean=X[:,1],X[:,2]; B=X[:,6:].reshape(len(X),5,5); T=B[:,0]; law=B[:,1]; M=Y[:,6:11]; mm=Y[:,2]; ho=dict((k[:3]+k[4:],y[3]) for k,y in zip(key,Y) if k[3]=='iso'); ho=np.array([ho.get(k[:3]+k[4:],np.nan) for k in key])
print('same fit: max |R2 difference| %.1e, max relative law difference %.1e'%(np.abs(Y[:,1]-r2).max(),np.nanmax(np.abs(Y[:,11:16]-law)/np.abs(law))))
lg=lambda a,b:np.abs(np.log(np.maximum(a/b,1e-2))); e=lg(mean[:,None]-law,mean[:,None]-T); ef=lg(mean[:,None]-(M-mm[:,None]+mean[:,None]),mean[:,None]-T); el=lg(mm[:,None]-law,mm[:,None]-M)
un=sn!='iso'; hi=un&(r2>=.95); lo=un&(r2<.95); neg=Y[:,4]<-1e-6*np.abs(Y[:,4:6]).max(1)
def row(n,m): print(f'{n:34s} n={m.sum():4d} '+' '.join('| 2^%d law: med %.3f 90%% %.3f >.2: %.1f%%, fit itself %.3f, law vs fit %.4f'%(J,np.nanmedian(e[m,j]),np.nanquantile(e[m,j],.9),100*np.nanmean(e[m,j]>.2),np.nanmedian(ef[m,j]),np.nanmedian(el[m,j])) for J,j in((10,2),(17,4))))
row('R2>=.95',hi); row('R2<.95',lo); row('R2 .8-.95',lo&(r2>=.8)); row('R2<.8',lo&(r2<.8)); row('R2 .95-.999',hi&(r2<.999)); row('R2>=.999',hi&(r2>=.999)); row('R2>=.95 without f1,f5',hi&(fid!=1)&(fid!=5))
for s in('toward','random','away','subspace'): row('R2>=.95 '+s,hi&(sn==s))
row('R2>=.95 convex fit',hi&~neg); row('R2>=.95 indefinite fit',hi&neg); row('R2 .95-.999 convex',hi&~neg&(r2<.999)); row('R2 .95-.999 indefinite',hi&neg&(r2<.999)); row('R2<.95 convex',lo&~neg); row('R2<.95 indefinite',lo&neg)
i=sn=='iso'; print('scales (iso cells): in-sample R2>=.95',(i&(r2>=.95)).sum(),'of',i.sum(),'; fresh R2 there: median %.4f, 5%% %.3f, share >=.9 %.3f'%(np.nanmedian(ho[i&(r2>=.95)]),np.nanquantile(ho[i&(r2>=.95)],.05),(ho[i&(r2>=.95)]>=.9).mean()),'; functions with a cell >=.95:',len(set(fid[hi])))
row('fresh R2>=.95',un&(ho>=.95)); row('fresh R2<.95',un&(ho<.95)); print('large error (>.2) at 2^10: %.1f%% above the line, %.1f%% below'%(100*np.nanmean(e[hi,2]>.2),100*np.nanmean(e[lo,2]>.2)),'; rank correlation of error and 1-R2: %.2f'%np.corrcoef(np.argsort(np.argsort(e[un,2])),np.argsort(np.argsort(1-r2[un])))[0,1])
m=hi&(fid!=5); print('R2>=.95 without f5: convex',(m&~neg).sum(),'indefinite',(m&neg).sum()); m=hi&(fid!=1)&(fid!=5); row('no f1,f5 convex',m&~neg); row('no f1,f5 indefinite',m&neg); dl=np.array([int(k[2]) for k in key])
[row('fit only, dim %d'%d,hi&(dl==d)) for d in(5,10,20)]
# signed components at R2>=.95: ln(law/G)=ln(law/fit)+ln(fit/G)
gl,gf,gt=mean[:,None]-law,mm[:,None]-M,mean[:,None]-T; S=lambda a,b:np.log(np.maximum(a,1e-12)/np.maximum(b,1e-12))
for J,j in((10,2),(17,4)):
    a,b=S(mm[:,None]-law,gf)[hi,j],S(gf,gt)[hi,j]; k=np.isfinite(a)&np.isfinite(b); a,b=a[k],b[k]
    print('2^%d signed: law vs fit median %+.4f, |.| 90%% %.3f; fit vs function median %+.4f, |.| 90%% %.3f; |fit part| larger in %.1f%%; where total >.1: %.1f%%; correlation %.2f'%(J,np.median(a),np.quantile(np.abs(a),.9),np.median(b),np.quantile(np.abs(b),.9),100*np.mean(np.abs(b)>np.abs(a)),100*np.mean((np.abs(b)>np.abs(a))[np.abs(a+b)>.1]),np.corrcoef(a,b)[0,1]))
