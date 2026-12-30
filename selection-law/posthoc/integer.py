"""after the test: errors of the controlled test against the integer N* instead of the real-valued crossing"""
import csv,os,numpy as np
H=os.path.dirname(os.path.abspath(__file__)); R=[r for i in range(5) for r in csv.reader(open(f'{H}/../math/t{i}.csv'))]; X=np.array([[float(x) for x in r[5:]] for r in R]); ex,b,ref,bs=X[:,0],X[:,1],X[:,2],X[:,6]; ok=(ex>1)&(ex<=400); ex,b,ref,bs=ex[ok],b[ok],ref[ok],bs[ok]
e=np.where(ex<40,np.log2(np.ceil(2**np.minimum(ex,40)-1e-9)),ex); d=np.abs(ref-e); print('median %.4f max %.3f, over .35 bits: %d (largest true count there %.1f draws); M4 excess %.3f'%(np.median(d),d.max(),(d>.35).sum(),2**e[d>.35].max(),(e-b-.5*np.log2(1+bs**2)).max()))
