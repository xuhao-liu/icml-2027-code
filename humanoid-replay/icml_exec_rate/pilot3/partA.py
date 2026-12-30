"""Part A: chaos floor, stepping clock, and the added-steps intervention; CPU MuJoCo (double), one process per job"""
import sys,os,json,time,hashlib
sys.path.insert(0,'/home/user8/borderline_run_storage/rejoin_split_20261222/transfer')
from trk import *; import trk
import multiprocessing as mp
OUT=Path('/data/private/user8/opensource/icml_exec_rate/pilot3'); KPT=np.load('/home/user8/borderline_run_storage/rejoin_learn_20261222/env.npz')['kpt']; T=1200; H=500; REP=4
def quat(w): # body-frame angular velocity not needed; helper for yaw removal
    y=np.arctan2(2*(w[0]*w[3]+w[1]*w[2]),1-2*(w[2]**2+w[3]**2)); c_,s_=np.cos(-y/2),np.sin(-y/2); return np.array([c_*w[0]-s_*w[3],c_*w[1]-s_*w[2],c_*w[2]+s_*w[1],c_*w[3]+s_*w[0]])
DD=None
def pts(Q,world=False):
    global DD
    if DD is None: DD=mj.MjData(c.model)
    O=np.empty((len(Q),14,3))
    for i,q in enumerate(Q):
        DD.qpos[:]=q
        if not world: DD.qpos[:2]=0.; DD.qpos[3:7]=quat(q[3:7])
        mj.mj_kinematics(c.model,DD); O[i]=DD.xpos[KPT]
    return O
def touch(ref):
    p=pts(ref,True)[:,[3,6]]; v=np.zeros((len(ref),2)); v[2:-3]=np.linalg.norm(p[5:]-p[:-5],axis=-1)/.1; sw=v>.4; td=np.zeros_like(sw); td[1:]=sw[:-1]&~sw[1:]; return td
def velocity(ref):
    v=np.zeros((len(ref),35)); 
    for i in range(len(ref)-1): mj.mj_differentiatePos(c.model,v[i],.02,ref[i],ref[i+1])
    v[-1]=v[-2]; return v
def steps(ref,st,n=4,per=20,amp=.45):
    """add n alternating in-place steps of per frames right after frame st (hip pitch, knee, ankle pitch), both feet re-planted n/2 times"""
    r=ref.copy()
    for k in range(n):
        a=6*(k%2); t=np.arange(per); b=amp*np.sin(np.pi*t/per)**2; j=st+10+k*per+t; r[j,7+a]-=b; r[j,7+a+3]+=2*b; r[j,7+a+4]-=b
    return r
def run(tr,st,n,noise,seed):
    """execute from frame st of tr for n frames; start = reference state at st plus joint noise"""
    q=tr['ref'][st:st+n+60]; v=tr['vel'][st:st+n+60]; sub=dict(tr); sub['ref']=q; sub['vel']=v
    for k,a in tr.items():
        if k not in('ref','vel') and isinstance(a,np.ndarray) and len(a)==len(tr['ref']): sub[k]=a[st:st+n+60]
    K=trk.G; d=K.start(sub); rng=np.random.default_rng(seed); d.qpos[7:]+=noise*rng.normal(size=29)
    if st>0: d.qvel[:]=v[0]
    mj.mj_forward(K.a.model if hasattr(K,'a') else c.model,d); O=np.empty((n,36)); O[0]=d.qpos
    for t in range(1,n):
        K.step()
        O[t]=np.nan_to_num(d.qpos)
    return O
def fell(o,r): z=lambda q:1-2*(q[:,4]**2+q[:,5]**2); return bool((np.abs(o[:,2]-r[:,2])>.25).any() or (z(o)<z(r)-.5).any())
def job(a):
    name,i=a; t0=time.time()
    if getattr(trk,'G',None) is None: trk.G=dict(v2=V2,sonic=Sonic)[name]()
    tr,_=c.get(i); tr=dict(tr); ref=tr['ref']
    if len(ref)<T+70: return None
    td=touch(ref); both=np.cumsum(td,0); R=dict(i=i,name=name)
    try:
        S=[run(tr,0,T,1e-6 if r<REP else 1e-2,100*r+1) for r in range(REP+2)]
        if any(fell(s,ref[:T]) for s in S): return dict(R,fell=1)
        P=[pts(s) for s in S]; ms=lambda a,b:((a-b)**2).sum(-1).mean(-1); pr=[(0,1),(2,3),(0,2),(1,3)]; fl=np.mean([ms(P[a],P[b]) for a,b in pr],0); R['small']=fl[500:].mean(); R['large']=np.mean([ms(P[4],P[a]) for a in range(4)]+[ms(P[5],P[a]) for a in range(4)],0)[500:].mean(); R['growth']=[float(x) for x in fl[[5,25,50,100,200,400,800]]]; R['floor']=fl[::5].tolist(); R['seg']=[]
        for st in (300,450,600):
            o=run(tr,st,H,1e-6,7); w=slice(st,st+H)
            if fell(o,ref[w]): R['seg'].append(dict(st=st,fell=1)); continue
            p=pts(o); x=np.mean([ms(p,P[r][w]) for r in range(REP)],0); n=(both[w]-both[st]).min(1); q=dict(st=st,x=x[::5].tolist(),n=n[::5].tolist()); 
            if both[min(st+230,T-1)].sum()==both[st].sum():
                # standing window: same start, with and without four added in-place steps
                e=dict(tr); e['ref']=steps(ref,st); e['vel']=velocity(e['ref']); s2=[run(e,0,st+260,1e-6,100*r+1) for r in range(REP)]; o2=run(e,st,260,1e-6,7)
                if not any(fell(s,e['ref'][:st+260]) for s in s2) and not fell(o2,e['ref'][st:st+260]): P2=[pts(s[st:]) for s in s2]; p2=pts(o2); q['xs']=np.mean([ms(p2,P2[r]) for r in range(REP)],0)[::5].tolist(); q['fs']=np.mean([ms(P2[a],P2[b]) for a,b in pr],0)[::5].tolist()
                else: q['steps_fell']=1
            R['seg'].append(q)
    except Exception as ex: return dict(R,error=repr(ex)[:200])
    R['sec']=time.time()-t0; return R
if __name__=='__main__':
    c.initialize(); name,num,np_=sys.argv[1],int(sys.argv[2]),int(sys.argv[3]); trk.G=None; z=np.load('/home/user8/borderline_run_storage/rejoin_learn_20261222/ht640.npz'); used=set(int(i) for i in z['idx']); ids=[i for i in range(len(c.entries)) if i not in used]; ids.sort(key=lambda i:hashlib.sha256(f'forget{i}'.encode()).hexdigest()); f=open(OUT/f'A_{name}{"_smoke" if num<20 else ""}.jsonl','w'); k=0; t0=time.time()
    with mp.get_context('fork').Pool(np_,maxtasksperchild=8) as pool:
        for r in pool.imap_unordered(job,[(name,i) for i in ids]):
            if r is None: continue
            f.write(json.dumps(r)+'\n'); f.flush(); k+=1
            if k%20==0 or num<20: print(k,round(time.time()-t0),{a:b for a,b in r.items() if a in('i','fell','error','small','large','sec')},flush=True)
            if k>=num: pool.terminate(); break
    print('JOB_OK')