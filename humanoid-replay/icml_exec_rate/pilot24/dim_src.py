from p10 import *
def other(f,first,m,T,seed=11):
    """clips of another file: long enough, torso pitch below 60 degrees, at most one third per category if categories exist; fixed shuffle"""
    z=np.load(L+f); n=z['n']; s0=np.cumsum(n)-n; q=z['q']; O=[i for i in np.flatnonzero(n>=T+5) if np.abs(2*(q[s0[i]:s0[i]+T,3]*q[s0[i]:s0[i]+T,5]-q[s0[i]:s0[i]+T,4]*q[s0[i]:s0[i]+T,6])).max()<np.sin(np.pi/3)]; O=np.array(O); np.random.default_rng(seed).shuffle(O); print(f,'clips long enough',len(O),{c:int((z['cat'][O]==c).sum()) for c in np.unique(z['cat'])} if 'cat' in z.files else '',flush=True); O=O[first:first+m]; print('used',O.tolist(),flush=True); return torch.tensor(np.stack([q[s0[i]:s0[i]+T] for i in O]).astype('f')).to(D)
