"""the correction network in the loop: every 0.2 s it reads the state and rewrites the knots the tracker has not read yet; one run of the motion, no search. Drift is written back as in the correction pass.
usage: loop.py first m T out net.pt arm ...    arm = copies:gain[:scale[:step]]    prints the error of a replay of the resulting fixed command (8 noisy copies), and the error inside the loop"""
import os,sys; sys.path[:0]=['/data/private/user8/opensource/icml_exec_rate/pilot20','/data/private/user8/opensource/icml_exec_rate/pilot21']
from gen import *; from learn import Pi
class Pol:
    def __init__(s,f): z=torch.load(f); s.n=Pi(z['C']).to(D); s.n.load_state_dict(z['pi']); s.n.eval()
    @torch.no_grad()
    def __call__(s,c): return s.n(c)
def run(o,Q,PI,copies=8,gain=.5,scale=1.,noise=1e-3,every=1):
    """returns fixed command [m,G,35] and the global errors inside the loop [m]"""
    m,T,_=Q.shape; R=copies; assert o.n==m*R; mid=torch.arange(m,device=D).repeat_interleave(R); G=T//KN+8; U=torch.zeros(m,G,35,device=D); off=torch.zeros(m,G,2,device=D); z=torch.zeros(m*R,dtype=torch.long,device=D); S=None; ids=torch.arange(m*R,device=D); X_=[]
    for t0 in range(0,T-1,KN):
        b=t0//KN
        if S is not None and PI is not None and b%every==0:
            c=feat(o,Q,U[mid],ids,z+t0,S['qp'],S['qv']) if False else featc(o,Q,U,mid,z+t0,S['qp'],S['qv']); x=PI(c).view(m*R,4,35); x=rotxy(x[:,None],head(Q[mid,z+t0]),True)[:,0].view(m,R,4,35).mean(1); n=min(4,G-b-2); U[:,b+2:b+2+n]+=scale*x[:,:n]*SC_
        F_=U[:,b:b+3].clone(); F_[...,:2]+=off[:,b:b+3]; cmd,ref=o.window(Q,mid,z+t0,KN+LA,F_[mid]); _,S,X=o.run(cmd,ref,KN,S,None if S is None else ids,None if S is None else z.bool(),keep=KN,noise=noise if S is None else 0.); X_.append(X)
        if gain: d=(X[:,-1,:2]-ref[:,KN,:2]).view(m,R,2).mean(1); b+=1; c=(-gain*(d+off[:,b+1]-off[:,b])).clamp(-.15,.15); off[:,b+2:]+=c[:,None]
    V=U.clone(); V[...,:2]+=off; X=torch.cat(X_,1); g=0; n=0
    for t in range(0,T-1,4): r=Q[mid,t+1]; g=g+(o.pts(X[:,t])-o.pts(r)).norm(dim=-1).mean(1); n+=1
    return V,100*(g/n).view(m,R).mean(1)
def featc(o,Q,U,mw,t0,q,v): return feat(o,Q,U,mw,t0,q,v)
if __name__=='__main__':
    os.chdir('/data/private/user8/opensource/icml_exec_rate/pilot21'); first,m,T=map(int,sys.argv[1:4]); out=sys.argv[4]; Q=fresh(first,m,T); m=len(Q); o8=TTC(m*8); res={}; pad=lambda U:torch.nn.functional.pad(U[:,:T//KN+6],(0,0,0,max(0,T//KN+6-U.shape[1])))
    for f in sys.argv[5].split(','):
        PI=None if f=='none' else Pol(f)
        for a in sys.argv[6:]:
            x=a.split(':'); R=int(x[0]); o=o8 if R==8 else TTC(m*R); V,gl=run(o,Q,PI,R,float(x[1]),float(x[2]) if len(x)>2 else 1.,every=int(x[3]) if len(x)>3 else 1); g,l,fa=score(o8,Q,pad(V)); res[f+' '+a]=dict(U=V.cpu(),g=g.cpu(),l=l.cpu(),f=fa.cpu(),loop=gl.cpu()); torch.save(res,out+'.pt'); print(f'{f} {a:12s} replay {g.mean():6.2f} cm median {g.median():.2f} local {l.mean():.2f} falls {100*fa.mean():.0f}% | inside the loop {gl.mean():.2f}',flush=True)
    print('JOB_OK')
