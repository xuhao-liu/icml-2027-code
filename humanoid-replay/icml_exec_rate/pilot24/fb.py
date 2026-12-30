"""replays with horizontal position feedback at run time: every 0.2 s each robot shifts the command knots it has not read yet by -g*(its own measured offset + change still in the pipe). No serial correction run.
usage: fb.py out first m T gains(list) arm-file ...   ('none' = unedited command; suffix :V = use the corrected command)     env TRK=h, LOC=sd of the position measurement in m (default 0), SRC"""
import os,sys,time,json; P_='/data/private/user8/opensource/icml_exec_rate/'; sys.path[:0]=[P_+'pilot20',P_+'pilot10']; A_=sys.argv; sys.argv=['x','r','n','o']; os.environ.setdefault('FAST','1'); from rj import *; from p10 import fresh; sys.argv=A_
out=sys.argv[1]; first,m,T=map(int,sys.argv[2:5]); HG=os.environ.get('TRK')=='h'; LOC=float(os.environ.get('LOC','0'))
if HG: sys.path.insert(0,P_+'pilot11'); from hg import HTTC,ema; TTC=HTTC
def replay(o,Q,U,g,R=8,noise=1e-3,seed=4321,loc=0.):
    """-> global error, local error, fall share per clip (cm, cm, fraction); same metric as p10.score"""
    m,T,_=Q.shape; mid=torch.arange(m,device=D).repeat_interleave(R); o.g.manual_seed(seed); G=T//KN+6; U=torch.nn.functional.pad(U[:,:G],(0,0,0,max(0,G-U.shape[1])))[mid].clone(); n=m*R; off=torch.zeros(n,G+4,2,device=D); z=torch.zeros(n,dtype=torch.long,device=D); ids=torch.arange(n,device=D); S=None; gl=lo=0.; c=0; bad=torch.zeros(n,dtype=torch.bool,device=D)
    for t0 in range(0,T-1,KN):
        b=t0//KN; cmd,ref=o.window(Q,mid,z+t0,KN+LA,U[:,b:b+3]); _,S,X=o.run(cmd,ref,KN,S,None if S is None else ids,None if S is None else z.bool(),keep=KN,noise=noise if S is None else 0.)
        for t in range(0,KN,2):
            if t0+t>=T-1: break
            p,r=o.pts(X[:,t]),o.pts(ref[:,t+1]); gl=gl+(p-r).norm(dim=-1).mean(1); p[...,:2]-=X[:,t,None,:2]; r[...,:2]-=ref[:,t+1,None,:2]; lo=lo+(p-r).norm(dim=-1).mean(1); c+=1
        bad|=(((X[:,:,2]-ref[:,1:KN+1,2]).abs()>.25)|((q2m(X[:,:,3:7])[...,2,:]*q2m(ref[:,1:KN+1,3:7])[...,2,:]).sum(-1)<np.cos(1.))).any(1)
        if g: d=X[:,-1,:2]-ref[:,KN,:2]+loc*torch.randn(n,2,device=D,generator=o.g); b+=1; s=(-g*(d+off[:,b+1]-off[:,b])).clamp(-.15,.15); U[:,b+2:,:2]+=s[:,None]; off[:,b+2:]+=s[:,None]
    f=lambda x:x.view(m,R).mean(1).cpu().numpy(); return 100*f(gl/c),100*f(lo/c),f(bad.float())
if __name__=='__main__':
    Q=fresh(first,m,T); Q=ema(Q) if HG else Q; m=len(Q); o=TTC(m*8); res={}; ix=np.random.default_rng(0).integers(0,m,(4000,m))
    for a in sys.argv[6:]:
        if a=='none': U=torch.zeros(m,T//KN+6,35,device=D)
        else: f,_,v=a.partition(':V'); U=torch.load(a[:-2] if a.endswith(':V') else a)['V' if a.endswith(':V') else 'U'].to(D)
        for g in map(float,sys.argv[5].split(',')):
            e,l,b=replay(o,Q,U,g,loc=LOC); k=f'{os.path.basename(a)[:44]}|{g:g}'; res[k]=dict(glob=e.tolist(),loc=l.tolist(),fall=b.tolist()); json.dump(res,open(out+'.json','w')); print(f'{k:50s} global {e.mean():.2f} [{np.quantile(e[ix].mean(1),.025):.2f},{np.quantile(e[ix].mean(1),.975):.2f}] median {np.median(e):.2f} | local {l.mean():.2f} | falls {100*b.mean():.1f}%',flush=True)
    print('JOB_OK')
