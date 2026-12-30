"""offline search on the training pool: 8 passes, N = 40, Ne = 9, as in the frozen method. usage: gen.py shard shards start stop"""
import os,sys,time; sys.path[:0]=['/data/private/user8/opensource/icml_exec_rate/pilot10','/data/private/user8/opensource/icml_exec_rate/pilot19']; from p10 import *; from pool import pool
def search(o,Q,p,N=40,ne=9,H=40,E_=20,U0=None,sd0=None,warm=0):
    """ttc4.par that also returns the final spread and the window cost of the mean at every pass. U0, sd0: another starting proposal; warm: hand-over passes without update before the first update"""
    m,T,_=Q.shape; st=torch.arange(0,T-1,E_,device=D); W=len(st); assert o.n==m*W*N; G=T//KN+1+(H+LA)//KN+2; k=H//KN+1; ke=E_//KN; pad=lambda x:torch.nn.functional.pad(x,(0,0,0,max(0,G-x.shape[1])))[:,:G].clone(); U=torch.zeros(m,G,35,device=D) if U0 is None else pad(U0); sd=SC_.expand(m,G,35).clone()
    if sd0 is not None: g0=min(G,sd0.shape[1]); sd[:,:g0]=sd0[:,:g0]
    mid=torch.arange(m,device=D).repeat_interleave(W*N); w=torch.arange(m*W,device=D); t0=st.repeat(m); mw=torch.arange(m,device=D).repeat_interleave(W); kn=(t0//KN)[:,None]+torch.arange(k,device=D); T0=t0.repeat_interleave(N); S=None; first=(T0==0); left=torch.where(t0==0,w+W-1,w-1).repeat_interleave(N)*N; C=[]
    for it in range(-warm,p+1):
        if it==p and U0 is not None and p==0 and warm==0: break
        mu=U[mw[:,None],kn]; s_=sd[mw[:,None],kn].clone(); s_[t0>0,0]=0.; V=mu[:,None]+s_[:,None]*torch.randn(m*W,N,k,35,device=D,generator=o.g); V[:,0]=mu; F_=V.flatten(0,1); cmd,ref=o.window(Q,mid,T0,H+LA,torch.cat((F_,F_[:,-1:]),1))
        if S is not None: S['qp']=S['qp'].clone(); S['qp'][left,:2]=ref[:,0,:2]
        c,S,_=o.run(cmd,ref,H,S,left if S is not None else None,None if S is None else first,keep=E_)
        if it<0: continue
        C.append(c.view(m*W,N,H)[:,0].mean(1).view(m,W))
        if it==p: break
        j=J(c,F_,E_).view(m*W,N); a,b=cem(j,V,ne); own=kn[:,1:ke+1]; U[mw[:,None],own]=a[:,1:ke+1]; sd[mw[:,None],own]=torch.maximum(b[:,1:ke+1],.1*SC_); z=t0==0; U[mw[z],0]=a[z,0]; sd[mw[z],0]=torch.maximum(b[z,0],.1*SC_)
    return U,sd,torch.stack(C) if C else None
if __name__=='__main__':
    sh,ns,a,b=map(int,sys.argv[1:5]); O,_,z=pool(); n=z['n']; s=np.cumsum(n)-n; q=z['q']; B=10; o=TTC(B*20*40); t0=time.time(); os.makedirs('data',exist_ok=True)
    for k in range(a,min(b,len(O)//B)):
        f=f'data/{k:04d}.npz'
        if k%ns!=sh or os.path.exists(f): continue
        id=O[k*B:(k+1)*B]; Q=torch.tensor(np.stack([q[s[i]+j*400:s[i]+(j+1)*400] for i,j in id]).astype('f')).to(D); o.g.manual_seed(1000+k); U,sd,C=search(o,Q,8); np.savez(f+'.tmp.npz',id=id,Q=Q.cpu().numpy(),U=U[:,:41].cpu().numpy(),sd=sd[:,:41].cpu().numpy(),C=C.cpu().numpy()); os.replace(f+'.tmp.npz',f)
        if (k-sh)%20<ns: print(k,'rms by pass',' '.join(f'{x:.2f}' for x in (C.mean((1,2)).sqrt()*100).tolist()),f's {time.time()-t0:.0f}',flush=True)
    print('JOB_OK')
