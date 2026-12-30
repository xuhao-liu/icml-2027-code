"""randomized foot replacement: write one random bit into each planted foot (placement +-3 cm), lift chosen feet twice, see which bit survives"""
import sys
sys.argv,ARGS=[sys.argv[0]],sys.argv[1:]
exec(open('/data/private/user8/opensource/icml_exec_rate/pilot3/partA.py').read().split("if __name__=='__main__':")[0])
N_=260; AMP=.03; TREAT={'sham':'','LL':'LL','RR':'RR','LR':'LR','RL':'RL'}; WHEN=(50,90); PER=24
def lift(ref,tag):
    r=ref.copy()
    for t0,s in zip(WHEN,tag): a=6*(s=='R'); t=np.arange(PER); b=.45*np.sin(np.pi*t/PER)**2; j=t0+t; r[j,7+a]-=b; r[j,7+a+3]+=2*b; r[j,7+a+4]-=b
    return r
def shift(q,sl,sr):
    """move the left/right foot by sl/sr metres along the heading with the pelvis fixed (damped least squares on the six leg joints)"""
    d=mj.MjData(c.model); d.qpos[:]=q; mj.mj_kinematics(c.model,d); mj.mj_comPos(c.model,d); w=q[3:7]; y=np.arctan2(2*(w[0]*w[3]+w[1]*w[2]),1-2*(w[2]**2+w[3]**2)); h=np.array([np.cos(y),np.sin(y),0.]); J=np.zeros((3,c.model.nv)); Jr=J.copy()
    for a,b,s in ((0,KPT[3],sl),(6,KPT[6],sr)):
        tp=d.xpos[b]+s*h; tq=d.xquat[b].copy(); ix=np.arange(6+a,12+a)
        for _ in range(60):
            mj.mj_kinematics(c.model,d); mj.mj_comPos(c.model,d); e=np.zeros(3); n=np.zeros(4); m=np.zeros(4); mj.mju_negQuat(n,d.xquat[b]); mj.mju_mulQuat(m,tq,n); mj.mju_quat2Vel(e,m,1.); E_=np.r_[tp-d.xpos[b],e]; mj.mj_jacBody(c.model,d,J,Jr,b); A=np.vstack([J[:,ix],Jr[:,ix]]); d.qpos[7+a:13+a]+=A.T@np.linalg.solve(A@A.T+1e-6*np.eye(6),E_)
        if np.linalg.norm(tp-d.xpos[b])>.003: return None
    return d.qpos.copy()
def rel(Q):
    """heading-frame foot positions relative to the pelvis [n,2,2], and the rest of the body: pelvis height, tilt and 8 upper points [n,-1]"""
    p=pts(Q); z=1-2*(Q[:,4]**2+Q[:,5]**2); up=p[:,[0,7,8,9,10,11,12,13]]; return p[:,[3,6]][...,:2]-p[:,:1,:2],np.concatenate([up.reshape(len(Q),-1),z[:,None]],1)
def job(a):
    i,st=a
    if getattr(trk,'G',None) is None: trk.G=dict(v2=V2,sonic=Sonic)[ARGS[0]]()
    try:
        tr,_=c.get(i); q0=tr['ref'][st:st+N_+60]; R=dict(i=i,st=st,ret={}); F0={}
        S={}
        for l in(-1,1):
            for r in(-1,1):
                S[l,r]=shift(q0[0],l*AMP,r*AMP)
                if S[l,r] is None: return dict(i=i,ik=1)
        for nm,tag in TREAT.items():
            ref=lift(q0,tag); v=velocity(ref); X={}; con=[]
            for (l,r),q in S.items():
                for k in range(2):
                    K=trk.G; d=K.start(dict(ref=ref,vel=v)); d.qpos[:]=q; d.qpos[7:]+=1e-3*np.random.default_rng(k).normal(size=29); d.qvel[:]=0.; mj.mj_forward(K.a.model if hasattr(K,'a') else c.model,d); O=np.empty((N_,36)); O[0]=d.qpos
                    for t in range(1,N_): K.step(); O[t]=d.qpos
                    if fell(O,ref[:N_]): return dict(i=i,fell=nm)
                    X[l,r,k]=rel(O)
            f=np.stack([np.stack([np.stack([X[l,r,k][0] for k in range(2)]) for r in(-1,1)]) for l in(-1,1)]) # [l,r,k,t,foot,2]
            dl=(f[1]-f[0]).mean((0,1))[:,0,0]/(2*AMP); dr=(f[:,1]-f[:,0]).mean((0,1))[:,1,0]/(2*AMP); u=np.stack([np.stack([np.stack([X[l,r,k][1][170:250:10].mean(0) for k in range(2)]) for r in(-1,1)]) for l in(-1,1)])
            # decode each bit from the rest of the body: train on seed 0, test on seed 1 and the reverse
            acc=[]
            for ax in (0,1):
                h=0
                for k in(0,1):
                    m=np.moveaxis(u,ax,0)[:,:,k]; t_=np.moveaxis(u,ax,0)[:,:,1-k]; w=(m[1]-m[0]).mean(0); b=(m[1]+m[0]).mean(0)/2; h+=((t_[1]-b)@w>0).sum()+((t_[0]-b)@w<0).sum()
                acc.append(h/8)
            R['ret'][nm]=dict(L=dl[::10].tolist(),R=dr[::10].tolist(),accL=acc[0],accR=acc[1],floor=float(np.abs(f[...,0,:,:,:]-f[...,1,:,:,:]).mean()) if False else float(np.abs(f[:,:,0]-f[:,:,1]).mean()))
        return R
    except Exception as ex: return dict(i=i,error=repr(ex)[:200])
def find(i):
    r=c.get(i)[0]['ref']
    if len(r)<N_+70: return None
    td=touch(r); p=pts(r[::5],True)[:,[3,6]]; ev=np.cumsum(td.any(1))
    for st in range(0,len(r)-N_-65,25):
        a=p[st//5:(st+N_)//5]
        if ev[st+N_]==ev[st] and np.ptp(a[...,:2],0).max()<.03 and np.ptp(a[...,2],0).max()<.02 and a[...,2].max()<.09: return (i,st)
    return None
if __name__=='__main__':
    c.initialize(); trk.G=None; num,np_=int(ARGS[1]),int(ARGS[2]); ids=sorted(range(len(c.entries)),key=lambda i:hashlib.sha256(f'bit{i}'.encode()).hexdigest())
    with mp.get_context('fork').Pool(np_) as pool: W=[x for x in pool.imap(find,ids[:1500]) if x][:num]
    print('standing windows',len(W),flush=True)
    with mp.get_context('fork').Pool(np_,maxtasksperchild=4) as pool: R=pool.map(job,W,chunksize=1)
    json.dump(R,open(OUT/f'footbit_{ARGS[0]}.json','w')); g=[r for r in R if 'ret' in r]; print(ARGS[0],'windows',len(R),'used',len(g),'ik fail',sum('ik' in r for r in R),'fell',sum('fell' in r for r in R),'error',[r for r in R if 'error' in r][:1]); rng=np.random.default_rng(0); H_=lambda p:0. if p in(0,1) else -p*np.log2(p)-(1-p)*np.log2(1-p)
    print('share of the written foot offset still present, at 0.9 s (before lifts) and 3.4-5 s (after); bits read from the rest of the body')
    M={}
    for nm in TREAT:
        row=[]
        for s in 'LR':
            x=np.array([np.mean(r['ret'][nm][s][17:25]) for r in g]); e=np.array([r['ret'][nm][s][4] for r in g]); M[nm,s]=x; b=[x[rng.integers(0,len(x),len(x))].mean() for _ in range(2000)]; ac=np.mean([r['ret'][nm]['acc'+s] for r in g]); row.append(f'{s}: {e.mean():5.2f} -> {x.mean():5.2f} [{np.percentile(b,2.5):.2f},{np.percentile(b,97.5):.2f}] median {np.median(x):5.2f}, decode {ac:.2f} = {1-H_(ac):.2f} bit')
        print(f'{nm:5s}','  |  '.join(row))
    I=(M['LL','R']-M['LL','L'])+(M['RR','L']-M['RR','R']); b=[I[rng.integers(0,len(I),len(I))].mean() for _ in range(2000)]; print(f'double dissociation (untouched minus lifted foot, LL and RR) {I.mean():.2f} [{np.percentile(b,2.5):.2f},{np.percentile(b,97.5):.2f}]'); print('JOB_OK')