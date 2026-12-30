"""progress of the parallel search when g consecutive windows are selected together. 4 hand-over passes without any update come first, so that pass 0 is the unedited motion with settled start states
usage: grp.py first m T out passes grp:N,Ne,g ...      per pass: window cost of the current mean (candidate 0) and the length of the move in units of the proposal"""
import os,sys,json,time; sys.path[:0]=['/data/private/user8/opensource/icml_exec_rate/pilot10','/data/private/user8/opensource/icml_exec_rate/pilot8','/data/private/user8/opensource/icml_exec_rate/pilot7']; from p10 import *
def search(o,Q,p,rule,H=40,E_=20):
    """ttc4.par with another update of the mean; returns knots, cost of the mean [pass,m,W], squared move per window [pass,m,W] in proposal units"""
    kind,x=rule.split(':'); x=[float(v) for v in x.split(',')]; N=int(x[0]); m,T,_=Q.shape; st=torch.arange(0,T-1,E_,device=D); W=len(st); assert o.n==m*W*N; G=T//KN+1+(H+LA)//KN+2; k=H//KN+1; ke=E_//KN; U=torch.zeros(m,G,35,device=D); sd=SC_.expand(m,G,35).clone(); mid=torch.arange(m,device=D).repeat_interleave(W*N); w=torch.arange(m*W,device=D); t0=st.repeat(m); mw=torch.arange(m,device=D).repeat_interleave(W); kn=(t0//KN)[:,None]+torch.arange(k,device=D); T0=t0.repeat_interleave(N); S=None; first=(T0==0); left=torch.where(t0==0,w+W-1,w-1).repeat_interleave(N)*N; gw=torch.arange(W,device=D)//int(x[2]); ng=int(gw.max())+1; C=[];M=[];A=[]
    for it in range(-4,p+1):
        mu=U[mw[:,None],kn]; s_=sd[mw[:,None],kn].clone(); s_[t0>0,0]=0.; Z=torch.randn(m*W,N,k,35,device=D,generator=o.g); Z[:,0]=0.
        V=mu[:,None]+s_[:,None]*Z; F_=V.flatten(0,1); cmd,ref=o.window(Q,mid,T0,H+LA,torch.cat((F_,F_[:,-1:]),1))
        if S is not None: S['qp']=S['qp'].clone(); S['qp'][left,:2]=ref[:,0,:2]
        c,S,_=o.run(cmd,ref,H,S,left if S is not None else None,None if S is None else first,keep=E_); 
        if it<0: continue
        C.append((c.view(m*W,N,H)[:,0].mean(1)).view(m,W))
        if it==p: break
        j=J(c,F_,E_).view(m*W,N)
        j=torch.zeros(m,ng,N,device=D).index_add_(1,gw,j.view(m,W,N))[:,gw].reshape(m*W,N); a,b=cem(j,V,int(x[1]))
        own=kn[:,1:ke+1]; new=a[:,1:ke+1]; M.append((((new-U[mw[:,None],own])/s_[:,1:ke+1].clamp(min=1e-9)).square().sum((1,2))).view(m,W)); U[mw[:,None],own]=new; sd[mw[:,None],own]=torch.maximum(b[:,1:ke+1],.1*SC_); z=t0==0; U[mw[z],0]=a[z,0]; sd[mw[z],0]=torch.maximum(b[z,0],.1*SC_)
    return U,torch.stack(C),torch.stack(M)
if __name__=='__main__':
    first,m,T=map(int,sys.argv[1:4]); out=sys.argv[4]; p=int(sys.argv[5]); Q=fresh(first,m,T); m=len(Q); Cl=TTC
    if os.environ.get('TRK')=='hgpt':
        sys.path.insert(0,'/data/private/user8/opensource/icml_exec_rate/pilot11'); from hg import HTTC,ema; Cl=HTTC; Q=ema(Q)
    W=len(range(0,T-1,20)); res={}; t0=time.time()
    for a in sys.argv[6:]:
        N=int(a.split(':')[1].split(',')[0]); k=max(1,min(m,int(os.environ.get('CAP',8192))//(W*N))); o=Cl(k*W*N); C=[];M=[];Us=[]
        for s in range(0,m,k): y=Q[s:s+k]; n=len(y); y=torch.cat((y,y[:1].expand(k-n,-1,-1))); u,c,mv=search(o,y,p,a); C.append(c[:,:n]); M.append(mv[:,:n]); Us.append(u[:n])
        del o; torch.cuda.empty_cache(); c=torch.cat(C,1); mv=torch.cat(M,1); res[a]=dict(cost=(1e4*c.mean(2)).cpu().tolist(),med=(1e4*c.median(2).values).cpu().tolist(),move=mv.mean(2).cpu().tolist()); json.dump(res,open(out+'.json','w')); torch.save(torch.cat(Us).cpu(),f'{out}_{a.replace(",","_").replace(":","")}.pt')
        print(f'{a:24s} | rms point error of the mean (cm) by pass '+' '.join(f'{x:.2f}' for x in (c.mean((1,2)).sqrt()*100).tolist())+' | move^2 '+' '.join(f'{x:.0f}' for x in mv.mean((1,2)).tolist())+f'  s {time.time()-t0:.0f}',flush=True)
    print('JOB_OK')