"""which benchmark clips may be used for training: not among numbers 24-116 of the shuffled list of long clips (24-71 now design, 72-116 reserve), and no near copy of a reserve or design clip"""
import numpy as np; from scipy.spatial import cKDTree
L='/home/user8/borderline_run_storage/rejoin_learn_20261222/'; z=np.load(L+'ht640.npz',allow_pickle=True); n=z['n']; s=np.cumsum(n)-n; q=z['q']; T=1500
O=[i for i in np.flatnonzero(n>=T+5) if np.abs(2*(q[s[i]:s[i]+T,3]*q[s[i]:s[i]+T,5]-q[s[i]:s[i]+T,4]*q[s[i]:s[i]+T,6])).max()<np.sin(np.pi/3)]
import re; u=[int(v) for v in re.search(r'used \[(.*?)\]',open('../pilot25/Bh.log').read()).group(1).split(',')]; O=np.array(O); np.random.default_rng(11).shuffle(O); print('order reproduced',O[24:72].tolist()==u)
ev=set(O[24:117].tolist()); des=O[24:72]; res=O[72:117]
def wins(idx,st):
    W=[];w=[]
    for i in idx:
        x=q[s[i]:s[i]+n[i],7:][::5]
        for k in range(0,len(x)-9,st): W.append(x[k:k+10].reshape(-1)); w.append(i)
    return np.array(W,'f'),np.array(w)
C=[i for i in range(len(n)) if i not in ev and n[i]>=405]; A,ai=wins(C,1); B,bi=wins(O[24:117],5); t=cKDTree(B); d,j=t.query(A,k=1,workers=8); r=d/np.sqrt(290); md={i:np.median(r[ai==i]) for i in C}; sh={i:(r[ai==i]<.08).mean() for i in C}; v=np.array(list(md.values())); print('candidates',len(C),'median distance to an evaluation clip, percentiles 0/1/5/50',np.percentile(v,[0,1,5,50]).round(3).tolist(),'with over 20% of windows closer than .08:',sum(x>.2 for x in sh.values()))
ok=[i for i in C if sh[i]<=.05 and md[i]>.10]; print('kept',len(ok),'8 s pieces',sum(int((n[i]-5)//400) for i in ok)); np.save('train_idx.npy',np.array(ok))
