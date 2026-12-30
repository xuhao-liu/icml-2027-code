"""window counts of the training sets"""
import torch,glob,sys
sh=lambda x:tuple(x.shape) if hasattr(x,'shape') else ([sh(a) for a in x[:12]] if isinstance(x,(list,tuple)) else ({k:sh(v) for k,v in list(x.items())[:12]} if isinstance(x,dict) else type(x).__name__))
for d in sys.argv[1:]:
    t=0
    for f in sorted(glob.glob(f'/dev/shm/xr31/{d}/*.pt')):
        z=torch.load(f,map_location='cpu',mmap=True)
        if t==0: print(d,f,len(z),sh(z[0]),flush=True)
        n=0
        for a in z:
            q=a if hasattr(a,'shape') else (list(a.values()) if isinstance(a,dict) else a); s=[x.shape[0] for x in (q if isinstance(q,(list,tuple)) else [q]) if hasattr(x,'shape') and x.dim()>1]; n+=s[0] if s else 0
        t+=n; print('  ',f[-10:],len(z),n,flush=True)
    print(d,'sum of leading dimensions',t,flush=True)