import torch
def psd(c,b,H,it=4000):
    """least squares for a cost (1,z)' S (1,z) that is nonnegative for every z: projection of the free quadratic fit on S >= 0 in the metric of a standard normal design, E(dc + db z + z'dH z)^2 = (dc + tr dH)^2 + |db|^2 + 2|dH|^2"""
    n,k=b.shape; sc=(c+torch.diagonal(H,dim1=1,dim2=2).sum(1)).abs(); c,b,H=c/sc,b/sc[:,None],H/sc[:,None,None]; S0=torch.zeros(n,k+1,k+1,dtype=c.dtype); S0[:,0,0]=c; S0[:,0,1:]=b/2; S0[:,1:,0]=b/2; S0[:,1:,1:]=H; I=torch.eye(k,dtype=c.dtype)
    def gr(S):
        d=S-S0; t=d[:,0,0]+torch.diagonal(d[:,1:,1:],dim1=1,dim2=2).sum(1); g=torch.zeros_like(d); g[:,0,0]=2*t; g[:,0,1:]=4*d[:,0,1:]; g[:,1:,0]=4*d[:,1:,0]; g[:,1:,1:]=2*t[:,None,None]*I+4*d[:,1:,1:]; return g
    def pr(S): l,V=torch.linalg.eigh(S); return (V*l.clamp(min=0)[:,None])@V.transpose(1,2)
    x=pr(S0); y=x; a=1.
    for _ in range(it): x1=pr(y-gr(y)/22); a1=(1+(1+4*a*a)**.5)/2; y=x1+(a-1)/a1*(x1-x); d=float((x1-x).abs().max()); x,a=x1,a1
    return x[:,0,0]*sc,2*x[:,0,1:]*sc[:,None],x[:,1:,1:]*sc[:,None,None],d
