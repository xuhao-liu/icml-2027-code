"""a fresh set of motions for a second frozen test: HumanTracker clips outside ht640.npz (all earlier work of this project used only those 640) and outside the lists of pilot 3; at least 30 s, pelvis pitch below 60 degrees, no near copies of training motions. Kinematics only, nothing is simulated here."""
import numpy as np,json,glob,re,time,sys
from scipy.spatial import cKDTree
B='/data/private/user8/datasets/HumanTracker_e93959fe/motions/'; L='/home/user8/borderline_run_storage/'; t0=time.time()
E=json.load(open(B+'test.json')); z=np.load(L+'rejoin_learn_20261222/ht640.npz',allow_pickle=True); n=z['n']; s=np.cumsum(n)-n; q=z['q']; used=set(int(i) for i in z['idx'])
print('entries',len(E),'in ht640',len(used))
# is idx the row of test.json, and are the arrays the same?
for k in (0,100,639):
    e=E[int(z['idx'][k])]; a=np.load(B+e['path']); x=a['qpos']; y=q[s[k]:s[k]+n[k]]; print(e,a.files,x.shape,y.shape,'max diff',float(np.abs(x[:len(y),7:]-y[:len(x),7:]).max()),float(np.abs((x[:len(y),:3]-x[:1,:3])-(y[:len(x),:3]-y[:1,:3])).max()))
p3=set()
for f in glob.glob('../pilot3/**/*.jsonl',recursive=True)+glob.glob(L+'**/A_*.jsonl',recursive=True)+glob.glob(L+'**/B_*.jsonl',recursive=True):
    for l in open(f):
        try: r=json.loads(l)
        except Exception: continue
        if isinstance(r,dict) and isinstance(r.get('i'),int): p3.add(r['i'])
print('indices in pilot 3 files',len(p3))
tilt=lambda x:np.abs(2*(x[:,3]*x[:,5]-x[:,4]*x[:,6])).max()<np.sin(np.pi/3)
C=[]
for i,e in enumerate(E):
    if i in used or i in p3 or e['frames']<1505: continue
    x=np.load(B+e['path'])['qpos']
    if len(x)<1505 or not tilt(x[:1500]): continue
    C.append((i,e['category'],x.astype('f')))
print('long, upright, never used',len(C),{c:sum(1 for a in C if a[1]==c) for c in set(a[1] for a in C)},round(time.time()-t0),flush=True)
def win(x,st): x=x[:,7:][::5]; return np.array([x[k:k+10].reshape(-1) for k in range(0,len(x)-9,st)],'f')
tr=np.load('../pilot27/train_idx.npy'); T=[win(q[s[i]:s[i]+n[i]],2) for i in range(640) if n[i]>60]
for f in ('rejoin_learn_20261222/train.npz','lafan_g1_20261227/lafA.npz'): v=np.load(L+f,allow_pickle=True); m=v['n']; r=np.cumsum(m)-m; T+=[win(v['q'][r[i]:r[i]+m[i]],3) for i in range(len(m)) if m[i]>60]
A=np.concatenate(T); mu=A.mean(0); W=np.linalg.svd(A[::23]-mu,full_matrices=False)[2][:20]; t=cKDTree((A-mu)@W.T); print('windows of earlier motions',len(A),round(time.time()-t0),flush=True)
keep=[]; sh=[]
for i,c,x in C:
    w=win(x[:1500],10); d,j=t.query((w-mu)@W.T,k=8,workers=16); r=np.sqrt(((A[j]-w[:,None])**2).mean(-1)).min(1); sh.append((r<.08).mean()); keep.append((r<.08).mean()<.25)
print('share of near-copied windows: quantiles',np.quantile(sh,[.1,.25,.5,.75,.9]).round(2),'kept',sum(keep))
C=[a for a,k in zip(C,keep) if k]; F=[win(x[:1500],10) for _,_,x in C]
# groups of near copies among the new motions (other takes or mirrored lengths)
g=list(range(len(C)))
for a in range(len(C)):
    tt=cKDTree((win(C[a][2][:1500],2)-mu)@W.T); wa=win(C[a][2][:1500],2)
    for b in range(a):
        d,j=tt.query((F[b]-mu)@W.T); r=np.sqrt(((wa[j]-F[b])**2).mean(-1))
        if (r<.08).mean()>.25:
            ga,gb=g[a],g[b]; g=[min(ga,gb) if v in (ga,gb) else v for v in g]
print('groups',len(set(g)),{c:(sum(1 for a in C if a[1]==c),len({g[k] for k,a in enumerate(C) if a[1]==c})) for c in set(a[1] for a in C)},round(time.time()-t0))
np.savez(L+'lafan_g1_20261227/htn.npz',q=np.concatenate([x[:1505+100] for _,_,x in C]),n=np.array([len(x[:1605]) for _,_,x in C]),idx=np.array([i for i,_,_ in C]),cat=np.array([c for _,c,_ in C]),group=np.array(g))
sp=[float(np.linalg.norm(x[50:1500,:2]-x[:1450,:2],axis=1).mean()) for _,_,x in C]; print('mean speed m/s quantiles',np.quantile(sp,[.1,.5,.9]).round(2)); print('JOB_OK')