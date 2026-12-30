import csv,numpy as np,collections
R=[r for i in range(5) for r in csv.reader(open(f't{i}.csv'))]; X=np.array([[float(x) for x in r[5:]] for r in R]); ex,b,ref,ga,li,di,bs=X[:,:7].T; ok=(ex>1)&(ex<=400); n=ok.sum(); print('cells',len(R),'used',n,'cells with nan',np.isnan(ex).sum())
print('M1 min exact-bound %.4f'%(ex-b)[ok].min()); e=np.abs(ref-ex); print('M2 median %.4f 95%% %.3f max %.3f'%(np.median(e[ok]),np.quantile(e[ok],.95),e[ok].max()))
rv=np.minimum.reduce([np.abs(np.minimum(v,1e4)-ex) for v in(ga,li,di)]); m=ok&(ex>=3); m2=m&(ex<=20); print('M3 closer than all rivals %.3f of %d; up to 20 bits %.3f of %d'%((e<rv)[m].mean(),m.sum(),(e<rv)[m2].mean(),m2.sum()))
print('M4 max of exact-bound-half log2(1+(beta s)^2): %.3f'%((ex-b-.5*np.log2(1+bs**2))[ok].max()), '| largest gap %.2f'%(ex-b)[ok].max())
g=collections.defaultdict(list)
for i,r in enumerate(R):
    if ok[i]: g[(r[0],r[1],r[3],r[4])].append(i)
D=np.array([(ex[i]-ex[j],ref[i]-ref[j],ga[i]-ga[j],min(li[i],1e4)-min(li[j],1e4)) for v in g.values() for a,i in enumerate(v) for j in v[:a]]); big=np.abs(D[:,0])>.5
print('M5 pairs',len(D),'mean |error of difference| refined %.3f gauss %.1f linear %.1f | direction right among %d: refined %.4f gauss %.3f linear %.3f | dim predicts 0; typical |difference| %.1f bits'%(*[np.abs(D[:,q]-D[:,0]).mean() for q in(1,2,3)],big.sum(),*[(np.sign(D[big,q])==np.sign(D[big,0])).mean() for q in(1,2,3)],np.median(np.abs(D[:,0]))))
