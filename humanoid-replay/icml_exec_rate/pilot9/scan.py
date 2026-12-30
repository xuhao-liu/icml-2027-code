"""time-parallel rollout: windows run at once, end states move right, world xy by a prefix sum (PROTOCOL.md). usage: scan.py first m T W,W,.. passes out"""
import sys,json,time; sys.path.insert(0,'/data/private/user8/opensource/icml_exec_rate/pilot7'); from ttc4 import *
def clips(first,m,T):
    O=[]
    for f in ('ht640.npz','val.npz','train.npz'):
        z=np.load(L+f); n=z['n']; s=np.cumsum(n)-n; q=z['q']
        for i in np.flatnonzero(n>=T+5):
            x=q[s[i]:s[i]+T]; w,X,y,Z=x[:,3:7].T
            if np.abs(2*(w*y-X*Z)).max()<np.sin(np.pi/3): O.append(x)
    np.random.default_rng(1).shuffle(O); print('clips long enough',len(O)); return torch.tensor(np.stack(O[first:first+m]).astype('f')).to(D)
def sequential(o,Q,noise):
    """one long run per clip, in the same 1 s pieces so the code path is the same"""
    m,T,_=Q.shape; assert o.n==m; mid=torch.arange(m,device=D); z=torch.zeros(m,dtype=torch.long,device=D); U=torch.zeros(m,2,35,device=D); S=None; XX=[]
    for t0 in range(0,T-1,50): cmd,ref=o.window(Q,mid,z+t0,50+LA,U); _,S,X=o.run(cmd,ref,50,S,None if S is None else mid,None if S is None else z.bool(),keep=50,noise=noise if t0==0 else 0.); XX.append(X)
    return torch.cat(XX,1)[:,:T-1]
def parallel(o,Q,W,P,hook):
    """every window starts at the reference xy (the policy cannot see it); hook(p, X) gets the stitched run after each pass"""
    m,T,_=Q.shape; st=torch.arange(0,T-1,W,device=D); k=len(st); n=m*k; assert o.n==n; mid=torch.arange(m,device=D).repeat_interleave(k); t0=st.repeat(m); U=torch.zeros(n,2,35,device=D); w=torch.arange(n,device=D); first=t0==0; left=torch.where(first,w+k-1,w-1); cmd,ref=o.window(Q,mid,t0,W+LA,U); S=None
    for p in range(1,P+1):
        if S is not None: j=S['qp'].clone(); j[left,:2]=torch.where(first[:,None],j[left,:2],ref[:,0,:2]); S['qp']=j
        _,S,X=o.run(cmd,ref,W,S,None if S is None else left,None if S is None else first,keep=W)
        Y=X.clone().view(m,k,W,36); s0=ref[:,0,:2].view(m,k,1,2); inc=Y[:,:,-1:,:2]-s0; off=torch.cat((torch.zeros(m,1,1,2,device=D),inc.cumsum(1)[:,:-1]),1)+s0[:,:1]; raw=Y.reshape(m,k*W,36)[:,:T-1].clone(); Y[...,:2]=Y[...,:2]-s0+off; hook(p,Y.reshape(m,k*W,36)[:,:T-1],raw)
def meas(o,Q,X,A):
    """per-clip rms distance of run X to run A, local and global, and per-clip readings of X"""
    m,H,_=A.shape; ix=torch.arange(0,H,5,device=D); P=lambda q:o.pts(q[:,ix].reshape(-1,36)).view(m,len(ix),14,3); loc=lambda p,q:torch.cat((p[...,:2]-q[:,ix][:,:,None,:2],p[...,2:]),-1); a,x=P(A),P(X); R=Q[:,1:H+1]; r=P(R); la,lx,lr=loc(a,A),loc(x,X),loc(r,R); rm=lambda d:d.square().sum(-1).mean((1,2)).sqrt()*100
    fall=(((X[:,:,2]-R[:,:,2]).abs()>.25)|((q2m(X[:,:,3:7])[...,2,:]*q2m(R[:,:,3:7])[...,2,:]).sum(-1)<np.cos(1.))).any(1); return dict(local=rm(lx-la),glob=rm(x-a),el=100*(lx-lr).norm(dim=-1).mean((1,2)),eg=100*(x-r).norm(dim=-1).mean((1,2)),fall=fall)
if __name__=='__main__':
    first,m,T=map(int,sys.argv[1:4]); Ws=[int(x) for x in sys.argv[4].split(',')]; P=int(sys.argv[5]); Q=clips(first,m,T); m=len(Q); t0=time.time(); o=TTC(m); A=sequential(o,Q,0.); B=[sequential(o,Q,z) for z in (1e-3,1e-3,0.)]; mA=meas(o,Q,A,A); F=[meas(o,Q,b,A) for b in B]; res=dict(A={k:v.cpu().tolist() for k,v in mA.items()},B=[{k:v.cpu().tolist() for k,v in f.items()} for f in F]); ok=lambda f:int((f['fall']==mA['fall']).sum()); keep=torch.ones(m,dtype=torch.bool,device=D)
    f0={k:(F[0][k]+F[1][k])/2 if k!='fall' else None for k in F[0]}; dr=lambda f,k:(f[k]-mA[k]).abs(); fl={k:(dr(F[0],k)+dr(F[1],k))/2 for k in ('el','eg')}
    for nm,f in zip(('rerun noise 1e-3','rerun noise 1e-3 (2)','rerun no noise'),F): print(f"{nm:26s} local {float(f['local'].mean()):.2f} cm global {float(f['glob'].mean()):.2f} cm | reads local err {float(mA['el'].mean()):.2f} off by {float(dr(f,'el').mean()):.3f}, global err {float(mA['eg'].mean()):.2f} off by {float(dr(f,'eg').mean()):.2f} | falls {int(mA['fall'].sum())}/{m} agree {ok(f)}",flush=True)
    del o; torch.cuda.empty_cache()
    for W in Ws:
        k=len(range(0,T-1,W)); o=TTC(m*k)
        def hook(p,X,raw):
            f=meas(o,Q,X,A); g=meas(o,Q,raw,A); ix=[torch.randint(m,(m,),device=D) for _ in range(400)]; ra=lambda a,b:(float(a.mean()/b.mean()),float(torch.stack([a[i].mean()/b[i].mean() for i in ix]).quantile(.975))); l,gl=ra(f['local'],f0['local']),ra(f['glob'],f0['glob']); e1,e2=float(dr(f,'el').mean()/fl['el'].mean()),float(dr(f,'eg').mean()/fl['eg'].mean()); res[f'W{W} P{p}']={k:v.cpu().tolist() for k,v in f.items()}
            print(f"W {W/50:.1f}s P{p} depth {W*p/50:5.1f}s | local ratio {l[0]:.2f} (<{l[1]:.2f}) global ratio {gl[0]:.2f} (<{gl[1]:.2f}) | reading errors x{e1:.2f} x{e2:.2f} | falls agree {ok(f)}/{m} | without prefix sum: global {float(g['glob'].mean()):.1f} against {float(f['glob'].mean()):.1f} cm  s {time.time()-t0:.0f}",flush=True); json.dump(res,open(sys.argv[6]+'.json','w'))
        parallel(o,Q,W,P,hook); del o; torch.cuda.empty_cache()
    print('JOB_OK')