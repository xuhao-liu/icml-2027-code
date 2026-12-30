"""near copies of the benchmark clips in the training motions: 1 s windows of 29 joint angles at 10 Hz, nearest training window; median over the clip, and the share of its windows closer than .08 rad"""
import numpy as np,time; from scipy.spatial import cKDTree
L='/home/user8/borderline_run_storage/rejoin_learn_20261222/'; t0=time.time()
def wins(f,st,idx=None):
    z=np.load(L+f); n=z['n']; s=np.cumsum(n)-n; q=z['q']; W=[];w=[]
    for i in (range(len(n)) if idx is None else idx):
        x=q[s[i]:s[i]+n[i],7:][::5]
        for k in range(0,len(x)-9,st): W.append(x[k:k+10].reshape(-1)); w.append(i)
    return np.array(W,'f'),np.array(w)
A,ai=wins('train.npz',2); z=np.load(L+'ht640.npz'); n=z['n']; s=np.cumsum(n)-n; q=z['q']; O=[i for i in np.flatnonzero(n>=1505) if np.abs(2*(q[s[i]:s[i]+1500,3]*q[s[i]:s[i]+1500,5]-q[s[i]:s[i]+1500,4]*q[s[i]:s[i]+1500,6])).max()<np.sin(np.pi/3)]
B,bi=wins('ht640.npz',10,O); V,vi=wins('val.npz',10); mu=A.mean(0); U,S,W=np.linalg.svd(A[::11]-mu,full_matrices=False); W=W[:24]; t=cKDTree((A-mu)@W.T); print('train windows',len(A),'test clips',len(O),round(time.time()-t0),flush=True)
for nm,X,xi in (('ht640',B,bi),('val',V,vi)):
    d,j=t.query((X-mu)@W.T,k=8,workers=8); r=np.sqrt(((A[j]-X[:,None])**2).mean(-1)).min(1); m=np.array([np.median(r[xi==i]) for i in np.unique(xi)]); c=np.array([(r[xi==i]<.08).mean() for i in np.unique(xi)]); print(nm,'median joint RMS rad to the closest training window: percentiles 0/1/5/50/95',np.percentile(m,[0,1,5,50,95]).round(3).tolist(),'| clips with over half their windows closer than .08:',int((c>.5).sum()),np.unique(xi)[c>.5].tolist()[:20],round(time.time()-t0),flush=True)
print('JOB_OK')
