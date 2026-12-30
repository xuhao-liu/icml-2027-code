"""HY-Motion rotations -> G1 qpos at 50 Hz, same steps as scripts/gen/hy_to_g1.py of the borderline repo (CPU only)
usage: bin/bl conv.py raw.npz out.npz workers"""
import sys,time,numpy as np
from concurrent.futures import ProcessPoolExecutor
P_='/data/private/user8/opensource/icml_exec_rate/pilot6/'; sys.path.insert(0,P_)
import hy_to_g1 as h
from gmr import retargeter_class
raw,out,nw=sys.argv[1],sys.argv[2],int(sys.argv[3]); J,PAR,MINV=h.wooden()
def r6(x):
    a=x.reshape(*x.shape[:-1],3,2) if R6=='cols' else x.reshape(*x.shape[:-1],2,3).swapaxes(-1,-2); u=a[...,0]/np.linalg.norm(a[...,0],axis=-1,keepdims=True); v=a[...,1]-(u*a[...,1]).sum(-1,keepdims=True)*u; v/=np.linalg.norm(v,axis=-1,keepdims=True); return np.stack((u,v,np.cross(u,v)),-1)
R6='cols'
def fk(loc,tr):
    T=len(loc); G=np.zeros((T,22,3,3)); P=np.zeros((T,22,3))
    for i in range(22):
        if i==0: G[:,0],P[:,0]=loc[:,0],J[0]+tr
        else: p=PAR[i]; G[:,i]=G[:,p]@loc[:,i]; P[:,i]=P[:,p]+np.einsum('tab,b->ta',G[:,p],J[i]-J[p])
    return P,G
def one(a):
    k,x,tr,az=a
    try:
        P,G=fk(r6(x.astype(np.float64)),tr.astype(np.float64)); P=P@h.Y2Z.T; G=np.einsum('ab,tjbc->tjac',h.Y2Z,G); fh=float(min(J[10,1],J[11,1])-MINV); feet=P[:,[h.BODY.index(b) for b in('L_Foot','R_Foot','L_Ankle','R_Ankle')],2]; P[...,2]-=float(np.quantile(feet.min(1),.02))-fh; q=h.R.from_matrix(G.reshape(-1,3,3)).as_quat(scalar_first=True).reshape(len(P),22,4)
        ret=retargeter_class()('smplx','unitree_g1',actual_human_height=float(J[15,1]-MINV)+.1,verbose=False); Q=np.stack([np.asarray(ret.retarget({h.gmr_name(n):[P[t,j],q[t,j]] for j,n in enumerate(h.BODY)}),dtype=np.float64) for t in range(len(P))]); Q=h.resample(Q,30.,50.); Q[:,2]-=h.robot_lowest_ankle(Q)-az; return k,Q.astype(np.float32),''
    except Exception as e: return k,None,f'{type(e).__name__}: {e}'
if __name__=='__main__':
    t0=time.time(); z=np.load(raw); names=[str(n) for n in z['names']]; m=len(z['jobs'])
    az=0.025264734620069305 # value recorded by the earlier conversion (confirm_v11 conversion_receipt.json)
    print('reference ankle height',az,flush=True); assert az==az
    jobs=[]
    for a,n in enumerate(names):
        Rr,Xx=z['R_'+n],z['X_'+n]; jobs+=[((a,i),Rr[i],Xx[i],az) for i in range(m)]
    O=None; bad=[]
    with ProcessPoolExecutor(nw) as ex:
        for c,(k,q,err) in enumerate(ex.map(one,jobs,chunksize=4)):
            if q is None: bad.append((names[k[0]],k[1],err)); continue
            if O is None: O=np.full((len(names),m,len(q),36),np.nan,np.float32)
            O[k]=q
            if c%2000==0: print(c,'of',len(jobs),'s',round(time.time()-t0),flush=True)
    np.savez(out,Q=O,names=z['names'],jobs=z['jobs']); print('failed',len(bad),bad[:3],'s',round(time.time()-t0)); print('JOB_OK')