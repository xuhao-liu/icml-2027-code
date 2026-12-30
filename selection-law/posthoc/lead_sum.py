import glob,os,numpy as np
H=os.path.dirname(os.path.abspath(__file__)); A=np.concatenate([np.load(f) for f in sorted(glob.glob(H+'/v/lead_*.npy'))]); T,l,c,law=A[:,6],A[:,7],A[:,10],A[:,13]; e=law-T; p=-c/l**2/np.log(2); p1=-c/(1+l**2)/np.log(2)
print('settings',len(A),'lambda',l.min().round(2),np.median(l).round(2),l.max().round(2),'c',c.min().round(2),np.median(c).round(2),c.max().round(2),'share c>0 %.3f'%(c>0).mean())
print('signed error of the law: median %.3f; leading term c/lam^2: median %.3f; c/(1+lam^2): %.3f'%(np.median(e),np.median(p),np.median(p1)))
for n,x in(('law',e),('law + c/lam^2',e-p),('law + c/(1+lam^2)',e-p1)): print(n,'median |error| %.3f 95%% %.3f'%(np.median(np.abs(x)),np.quantile(np.abs(x),.95)))
print('correlation of error and leading term %.2f'%np.corrcoef(e,p1)[0,1])
