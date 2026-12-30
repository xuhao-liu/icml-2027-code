"""score generated motions: execution by the other tracker (SONIC, CPU), foot skating, floor penetration, feature distance to data"""
import sys
sys.argv,ARGS=[sys.argv[0]],sys.argv[1:]
exec(open('/data/private/user8/opensource/icml_exec_rate/pilot3/partA.py').read().split("if __name__=='__main__':")[0])
L_='/home/user8/borderline_run_storage/rejoin_learn_20261222/'
def feats(Q,W=100):
    w,x,y,z=np.moveaxis(Q[...,3:7],-1,0); yaw=np.unwrap(np.arctan2(2*(w*z+x*y),1-2*(y*y+z*z)),axis=1); pit=np.arcsin(np.clip(2*(w*y-z*x),-1,1)); rol=np.arctan2(2*(w*x+y*z),1-2*(x*x+y*y)); v=np.gradient(Q[...,:2],.02,axis=1); c_,s_=np.cos(yaw),np.sin(yaw); X=np.concatenate([Q[...,7:],np.stack([c_*v[...,0]+s_*v[...,1],-s_*v[...,0]+c_*v[...,1],Q[...,2],np.gradient(yaw,.02,axis=1),pit,rol],-1)],-1); n=X.shape[1]//W; X=X[:,:n*W].reshape(-1,W,X.shape[-1]); return np.concatenate([X.mean(1),X.std(1),np.diff(X[...,:29],axis=1).std(1)*50],1)
def frechet(a,b): m,s=b.mean(0),b.std(0)+1e-6; a,b=(a-m)/s,(b-m)/s; import scipy.linalg as sl; A,B=np.cov(a.T),np.cov(b.T); r=sl.sqrtm(A@B).real; return float(((a.mean(0)-b.mean(0))**2).sum()+np.trace(A+B-2*r))
def one(a):
    key,i=a; q=Z[key][i].astype(float); 
    if getattr(trk,'G',None) is None: trk.G=Sonic()
    p=pts(q,True)[:,[3,6]]; v=np.linalg.norm(p[2:]-p[:-2],axis=-1)[:, :]/.04; low=p[1:-1,:,2]<H0; skate=float((v*low).sum()/max(low.sum(),1)); d=mj.MjData(c.model); pen=[]
    for t in range(0,len(q),5): d.qpos[:]=q[t]; mj.mj_kinematics(c.model,d); mj.mj_comPos(c.model,d); mj.mj_collision(c.model,d); pen.append(max(0.,-min([d.contact[k].dist for k in range(d.ncon)],default=0.)))
    try: o=run(dict(ref=np.concatenate([q,np.repeat(q[-1:],70,0)]),vel=velocity(np.concatenate([q,np.repeat(q[-1:],70,0)]))),0,len(q),0.,0); f=fell(o,q); e=float(100*(((pts(o)-pts(q))**2).sum(-1).mean())**.5)
    except Exception as ex: f,e=True,float('nan')
    return dict(key=key,i=i,fell=f,err=e,skate=100*skate,pen=1000*float(np.mean(pen)))
if __name__=='__main__':
    c.initialize(); trk.G=None; tag,np_=ARGS[0],int(ARGS[1]); Z=dict(np.load(OUT/f'C_{tag}.npz')); z=np.load(L_+'val.npz'); n=z['n']; s=np.cumsum(n)-n; Q=z['q'].astype(float); D_=[Q[s[i]:s[i]+n[i]//100*100] for i in range(len(n)) if n[i]>=100]; FD=np.concatenate([feats(q[None]) for q in D_]); hs=np.concatenate([pts(q[::20],True)[:,[3,6],2].ravel() for q in D_[:150]]); H0=np.percentile(hs,20)+.015; print('stance ankle height threshold m',round(float(H0),3),flush=True)
    J=[(k,i) for k in Z for i in range(len(Z[k]))]
    with mp.get_context('fork').Pool(np_,maxtasksperchild=40) as pool: R=pool.map(one,J,chunksize=4)
    json.dump(R,open(OUT/f'evalC_{tag}.json','w')); arms=[]; [arms.append(k.rsplit('_',1)[0]) for k in Z if k.rsplit('_',1)[0] not in arms]; seeds=sorted({k.rsplit('_',1)[1] for k in Z}); print('arm    | completion % by SONIC | error cm | skating cm/s | penetration mm | feature distance   (per seed)')
    for a in arms:
        g=lambda f:' '.join(f'{f([r for r in R if r["key"]==f"{a}_{s_}"]):6.2f}' for s_ in seeds); print(f'{a:6s} |',g(lambda x:100-100*np.mean([r['fell'] for r in x])),'|',g(lambda x:np.nanmean([r['err'] for r in x if not r['fell']])),'|',g(lambda x:np.mean([r['skate'] for r in x])),'|',g(lambda x:np.mean([r['pen'] for r in x])),'|',' '.join(f'{frechet(feats(Z[f"{a}_{s_}"].astype(float)),FD):6.2f}' for s_ in seeds),flush=True)
    print('JOB_OK')