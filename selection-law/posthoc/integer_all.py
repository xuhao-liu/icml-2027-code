"""After the test: every rule of the controlled, same-proposal and inverse tests scored again with the integer N* (reference count rounded up) in place of the real-valued count. The frozen scoring scripts run unchanged except for that one step."""
import os,sys,numpy as np
H=os.path.dirname(os.path.abspath(__file__)); up=lambda x:np.where(x<40,np.log2(np.ceil(2.**np.minimum(x,40)-1e-9)),x)
def go(d,f,a,b,argv=()):
    s=open(f'{H}/../{d}/{f}').read(); assert s.count(a)==1,(d,s.count(a)); s=s.replace(a,b); os.chdir(f'{H}/../{d}'); sys.argv=[f,*argv]; print('==',d); exec(compile(s,f,'exec'),{'up':up,'__file__':f'{H}/../{d}/{f}','__name__':'x'})
go('math','verdict.py','ex,b,ref,ga,li,di,bs=X[:,:7].T;','ex,b,ref,ga,li,di,bs=X[:,:7].T; ex=up(ex);')
go('math_m6','verdict6.py','ex=X[:,0]; ok','ex=up(X[:,0]); X[:,0]=ex; ok')
go('inverse','verdict.py','T,se=X[:,4],X[:,5]','X[:,4]=up(X[:,4]); T,se=X[:,4],X[:,5]',['test'])
