"""parallel windows + bake against sequential command optimization (PROTOCOL.md)
usage: p10.py first m T out arm ...   arm = seq:I,N,H,E | par:p,N | bake  each followed by optional +g for bake gains, e.g. seq:4,80,40,20+0+.5  par:4,40+.5+1  bake+.5+1   (gain 0 = no bake)"""
import sys,json,time; sys.path[:0]=['/data/private/user8/opensource/icml_exec_rate/pilot11','/data/private/user8/opensource/icml_exec_rate/pilot10','/data/private/user8/opensource/icml_exec_rate/pilot8','/data/private/user8/opensource/icml_exec_rate/pilot7']; from ttc4 import *; from audit import seqf
from hg import HTTC as TTC,ema
def used():
    """the 48 clips of the 20 s runs"""
    z=np.load(L+'train.npz'); n=z['n']; s=np.cumsum(n)-n; q=z['q']; O=[]
    for i in np.flatnonzero(n>=1005):
        w,X,y,Z=q[s[i]:s[i]+1000][:,3:7].T
        if np.abs(2*(w*y-X*Z)).max()<np.sin(np.pi/3): O.append(i)
    O=np.array(O); np.random.default_rng(7).shuffle(O); return O[:48].tolist()
def fresh(first,m,T,seed=7):
    z=np.load(L+'train.npz'); n=z['n']; s=np.cumsum(n)-n; q=z['q']; O=[]
    for i in np.flatnonzero(n>=T+5):
        x=q[s[i]:s[i]+T]; w,X,y,Z=x[:,3:7].T
        if np.abs(2*(w*y-X*Z)).max()<np.sin(np.pi/3): O.append(i)
    O=np.array(O); np.random.default_rng(seed).shuffle(O);
    if T>1000: ex=set(used()); O=np.array([i for i in O if i not in ex])
    print('clips long enough',len(O),flush=True); return torch.tensor(np.stack([q[s[i]:s[i]+T] for i in O[first:first+m]]).astype('f')).to(D)
def bake(o,Q,U,g,R=8,noise=1e-3):
    """one run of R noisy copies per clip; the mean drift moves every knot the policy has not read yet. returns a fixed command"""
    m,T,_=Q.shape; assert o.n==m*R; mid=torch.arange(m,device=D).repeat_interleave(R); G=T//KN+6; U=torch.nn.functional.pad(U,(0,0,0,max(0,G-U.shape[1]))).clone(); off=torch.zeros(m,U.shape[1]+4,2,device=D); z=torch.zeros(m*R,dtype=torch.long,device=D); S=None; ids=torch.arange(m*R,device=D)
    for t0 in range(0,T-1,KN):
        b=t0//KN; F_=U[mid,b:b+3]; cmd,ref=o.window(Q,mid,z+t0,KN+LA,F_); _,S,X=o.run(cmd,ref,KN,S,None if S is None else ids,None if S is None else z.bool(),keep=KN,noise=noise if S is None else 0.)
        d=(X[:,-1,:2]-ref[:,KN,:2]).view(m,R,2).mean(1); b+=1; c=(-g*(d+off[:,b+1]-off[:,b])).clamp(-.15,.15); U[:,b+2:,:2]+=c[:,None]; off[:,b+2:]+=c[:,None]
    return U
def wbake(o,Q,U,g,R=8,B=100,Wb=50,noise=1e-3):
    """bake in windows of Wb frames with B frames of warm-up, all at once; prefix sums join the moves and remove the border mismatch"""
    m,T,_=Q.shape; tk=torch.arange(0,T-1,Wb,device=D); K=len(tk); s=(tk-B).clamp(min=0); n=m*K; assert o.n==n*R; nq=(B+Wb)//KN; G=T//KN+6; U=torch.nn.functional.pad(U,(0,0,0,max(0,G-U.shape[1]))).clone(); mo=torch.arange(m,device=D).repeat_interleave(K); s0=s.repeat(m); kn=(s0//KN)[:,None]+torch.arange(nq+4,device=D); UL=U[mo[:,None],kn.clamp(max=U.shape[1]-1)].clone(); off=torch.zeros(n,nq+4,2,device=D); Dm=torch.zeros(n,nq+1,2,device=D); wr=torch.arange(n,device=D).repeat_interleave(R); ids=torch.arange(n*R,device=D); S=None; no=torch.zeros(n*R,dtype=torch.bool,device=D)
    for q in range(nq):
        cmd,ref=o.window(Q,mo[wr],s0[wr]+q*KN,KN+LA,UL[wr,q:q+3]); _,S,X=o.run(cmd,ref,KN,S,None if S is None else ids,None if S is None else no,keep=KN,noise=noise if S is None else 0.)
        d=(X[:,-1,:2]-ref[:,KN,:2]).view(n,R,2).mean(1); Dm[:,q+1]=d; b=q+1; c=(-g*(d+off[:,b+1]-off[:,b])).clamp(-.15,.15); UL[:,b+2:,:2]+=c[:,None]; off[:,b+2:]+=c[:,None]
    a=((tk-s)//KN).repeat(m); j=torch.arange(Wb//KN,device=D); w=torch.arange(n,device=D); inc=(off[w[:,None],a[:,None]+j+1]-off[w[:,None],a[:,None]+j]).view(m,-1,2); O=torch.cat((torch.zeros(m,1,2,device=D),inc.cumsum(1)),1); d0=Dm[w,a].view(m,K,2); d1=Dm[w,a+Wb//KN].view(m,K,2); x=torch.cat((torch.zeros(m,1,2,device=D),(d1[:,:-1]-d0[:,1:]).cumsum(1)),1); x=torch.cat((x,x[:,-1:]),1)
    f=torch.arange(O.shape[1],device=D)/(Wb//KN); i=f.long().clamp(max=K); r=(f-i)[None,:,None]; O=O-(x[:,i]*(1-r)+x[:,(i+1).clamp(max=K)]*r); k=min(O.shape[1],U.shape[1]); U[:,:k,:2]+=O[:,:k]; U[:,k:,:2]+=O[:,k-1:k]; return U
def score(o,Q,U,R=8,noise=1e-3,seed=4321):
    m,T,_=Q.shape; assert o.n==m*R; mid=torch.arange(m,device=D).repeat_interleave(R); o.g.manual_seed(seed); cmd,ref=o.window(Q,mid,torch.zeros_like(mid),T+LA,U[mid]); H=T-1; _,_,X=o.run(cmd,ref,H,noise=noise); g=l=0;c=0
    for t in range(0,H,2): p,r=o.pts(X[:,t]),o.pts(ref[:,t+1]); g=g+(p-r).norm(dim=-1).mean(1); p[...,:2]-=X[:,t,None,:2]; r[...,:2]-=ref[:,t+1,None,:2]; l=l+(p-r).norm(dim=-1).mean(1); c+=1
    fall=(((X[:,:,2]-ref[:,1:H+1,2]).abs()>.25)|((q2m(X[:,:,3:7])[...,2,:]*q2m(ref[:,1:H+1,3:7])[...,2,:]).sum(-1)<np.cos(1.))).any(1).float(); f=lambda x:x.view(m,R).mean(1); return 100*f(g/c),100*f(l/c),f(fall)
if __name__=='__main__':
    first,m,T=map(int,sys.argv[1:4]); out=sys.argv[4]; Q=ema(fresh(first,m,T)); m=len(Q); o8=TTC(m*8); t0=time.time(); res={}; ix=[torch.randint(m,(m,),device=D) for _ in range(500)]; best=[None]
    def show(nm,U,st):
        U=torch.nn.functional.pad(U,(0,0,0,max(0,T//KN+6-U.shape[1]))); g,l,f=score(o8,Q,U); b=torch.stack([g[i].mean() for i in ix]); res[nm]=dict(glob=g.cpu().tolist(),loc=l.cpu().tolist(),fall=f.cpu().tolist(),steps=st); json.dump(res,open(out+'.json','w')); torch.save(U.cpu(),f'{out}_{nm}.pt'); print(f'{nm:28s} replay {float(g.mean()):6.2f} cm [{float(b.quantile(.025)):.2f},{float(b.quantile(.975)):.2f}] median {float(g.median()):.2f} | local {float(l.mean()):.2f} | falls {100*float(f.mean()):.1f}% | steps {st}  s {time.time()-t0:.0f}',flush=True)
    show('nominal',torch.zeros(m,T//KN+6,35,device=D),0)
    for a in sys.argv[5:]:
        x=a.split('+'); nm=x[0]; gs=[v if v[0]=='w' else float(v) for v in x[1:]] or [0.]
        if nm=='bake': U=torch.zeros(m,T//KN+6,35,device=D); st=0
        elif nm[:3]=='ens':
            import rob; I,N,M=map(int,nm.split(':')[1].split(',')); k=max(1,min(m,8192//(N*M))); o=TTC(k*N*M); O=[]
            for s in range(0,m,k): y=Q[s:s+k]; c=len(y); y=torch.cat((y,y[:1].expand(k-c,-1,-1))); O.append(rob.opt(o,y,I,N,M,40,20,1,reset=nm[:4]=='ens0')[0][:c])
            U=torch.cat(O); st=len(range(0,T-1,20))*(I*40+20); del o
        elif nm[:3]=='seq':
            I,N,H,E_=map(int,nm.split(':')[1].split(',')); k=max(1,min(m,2048//N)); o=TTC(k*N); O=[]
            for s in range(0,m,k): y=Q[s:s+k]; c=len(y); y=torch.cat((y,y[:1].expand(k-c,-1,-1))); O.append(seqf(o,y,I,N,H,E_,1,2,nm[:4]=='seq0')[0][:c])
            U=torch.cat(O); st=len(range(0,T-1,E_))*(I*H+E_); del o
        else:
            p,N=map(int,nm.split(':')[1].split(',')); W=len(range(0,T-1,20)); k=max(1,min(m,8192//(W*N))); o=TTC(k*W*N); O=[]
            for s in range(0,m,k): y=Q[s:s+k]; c=len(y); y=torch.cat((y,y[:1].expand(k-c,-1,-1))); O.append(par(o,y,p,N,40,20,joint=nm[:5]=='joint')[:c])
            U=torch.cat(O); st=p*40; del o
        torch.cuda.empty_cache()
        for g in gs:
            b=nm.replace(':','').replace(',','_')
            if isinstance(g,str): ow=TTC(m*8*len(range(0,T-1,50))); V=wbake(ow,Q,U,float(g[1:])); del ow; torch.cuda.empty_cache(); show(b+'_'+g,V,st+150)
            else: show(b+(f'_bake{g:g}' if g else ''),bake(o8,Q,U,g) if g else U,st+(T if g else 0))
    print('JOB_OK')