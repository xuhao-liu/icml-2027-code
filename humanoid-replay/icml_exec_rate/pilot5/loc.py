"""Part 1 of PROTOCOL.md: is a fall in window i visible to a short local simulation?"""
import sys,time,json,numpy as np,torch
sys.path.insert(0,'/data/private/user8/opensource/icml_exec_rate/gen'); from mdm import *
sys.path.insert(0,'/data/private/user8/opensource/icml_exec_rate/pilot3')
D='cuda:0'; T=1000; S=100; K=T//S; KT=20
class Check:
    def __init__(s,n=2048): s.n=n; s.e=E.Env(n,D,motions='val.npz',lim=2); s.e.train=False; s.fk=s.e.fk
    @torch.no_grad()
    def run(s,Q,mid,st,H,kick,noise=0.,seed=0):
        """Q [m,T,36]; world w runs motion mid[w] from frame st[w] for H frames; kick [w,K] heading-frame angle (rad) and size kick[1].
        a fallen world is put back on the reference at the next window start. returns fall flags per window [w,K] (nan = not simulated)"""
        e=s.e; W=len(mid); out=[]; T=Q.shape[1]; K=T//S
        for b in range(0,W,s.n):
            m=mid[b:b+s.n]; z=st[b:b+s.n]; ang=kick[0][b:b+s.n]; k0=len(m); pad=s.n-k0
            if pad: m=torch.cat((m,m[:1].expand(pad))); z=torch.cat((z,z[:1].expand(pad))); ang=torch.cat((ang,ang[:1].expand(pad,-1)))
            ids=torch.arange(s.n,device=D); u,inv=m.unique(return_inverse=True); e.M=Mot(Q[u],s.fk,D); e.reset(ids,z.clamp(min=1),inv); g=torch.Generator(device=D).manual_seed(seed)
            if noise: e.qp[:,7:]+=noise*torch.randn(s.n,29,device=D,generator=g)
            F_=torch.full((s.n,K),float('nan'),device=D); down=torch.zeros(s.n,dtype=torch.bool,device=D)
            for h in range(H):
                if h%50==0: torch.cuda.empty_cache()
                t=e.t.clone(); live=t<T-1; w=(t//S).clamp(max=K-1); f=t%S
                back=torch.nonzero(down&(f==0)&live)[:,0]
                if len(back): e.reset(back,t[back],inv[back]); down[back]=False
                hit=torch.nonzero((f==KT)&live)[:,0]
                if len(hit): R=q2m(e.M.q[e.at(0)][hit][:,3:7]); y=torch.atan2(R[:,1,0],R[:,0,0])+ang[hit,w[hit]]; e.qv[hit,0]+=kick[1]*torch.cos(y); e.qv[hit,1]+=kick[1]*torch.sin(y)
                e.sense(); a=e.net(e.base(),e.C); e.physics(a); e.t+=1; q=torch.nan_to_num(e.qp); r=e.M.q[e.at(0)]; bad=~(((q[:,2]-r[:,2]).abs()<.25)&((q2m(q[:,3:7])[:,2]*q2m(r[:,3:7])[:,2]).sum(-1)>np.cos(1.)))
                F_[ids[live],w[live]]=torch.nan_to_num(F_[ids[live],w[live]],nan=0.); new=bad&~down&live; F_[ids[new],w[new]]=1.; down|=bad
                x=torch.nonzero(down)[:,0]
                if len(x): ref=e.M.q[e.at(0)][x]; e.qp[x]=ref; e.qv[x]=0. # parked until the next window start
            out.append(F_[:k0])
        return torch.cat(out)
def kappa(a,b): a,b=a.double(),b.double(); po=(a==b).double().mean(); pe=a.mean()*b.mean()+(1-a.mean())*(1-b.mean()); return float((po-pe)/(1-pe))
def gen(w,seed,ck='mdm_20k.pt',L_=T):
    from partC import sample
    z=torch.load(ROOT+ck,map_location=D); net=Net().to(D); net.load_state_dict(z['ema']); net.eval(); mu,sd=z['mu'].to(D),z['sd'].to(D); return torch.cat([sample(net,mu,sd,64,seed+i,'none',type('P',(),{})(),0)[0] for i in range(w//64)])
def real(num):
    O=[]
    for f in ('val.npz','ht640.npz'):
        z=np.load(L+f); m=z['n']; s=np.cumsum(m)-m; q=z['q']
        for i in np.flatnonzero(m>=T+5):
            x=q[s[i]:s[i]+T]; w,X,y,Z=x[:,3:7].T
            if np.abs(2*(w*y-X*Z)).max()<np.sin(np.pi/3): O.append(x)
    np.random.default_rng(1).shuffle(O); return torch.tensor(np.stack(O[:num]).astype('f')).to(D)
def ang(num,seed): return torch.rand(num,K,device=D,generator=torch.Generator(device=D).manual_seed(seed))*2*np.pi
if __name__=='__main__':
    t0=time.time(); C_=Check(); el=lambda:round(time.time()-t0); M=4; A=ang(M,77)
    R=real(512); m=len(R); mid=torch.arange(m,device=D).repeat_interleave(M); z=torch.zeros(m*M,dtype=torch.long,device=D); ka=A.repeat(m,1); print('real clips',m,flush=True); s=None
    for k in (.4,.6,.8,1.,1.25,1.5):
        f=C_.run(R,mid,z,T-1,(ka,k)); one=float(f.mean()); any4=float(f.view(m,M,K).amax(1).mean()); print(f'kick {k}: window fails in one world {100*one:.2f}%, in any of 4 {100*any4:.2f}%, whole 20 s motion holds {100*float((f.view(m,-1).amax(1)==0).float().mean()):.1f}%  s {el()}',flush=True)
        if any4<=.05: s=k
        if any4>.05: break
    s=s or .4; print('chosen kick size',s,flush=True)
    Q=gen(512,2000); m=len(Q); mid=torch.arange(m,device=D).repeat_interleave(M); z=torch.zeros(m*M,dtype=torch.long,device=D); ka=A.repeat(m,1); torch.save(Q.cpu(),'Q.pt')
    for ks in sorted({s,1.25*s,1.6*s}):
        f0=C_.run(Q,mid,z,T-1,(ka,ks)); f1=C_.run(Q,mid,z,T-1,(ka,ks),1e-4,1); g=lambda f:f.view(m,M,K).amax(1); a0,a1=g(f0),g(f1); kr=kappa(a0,a1); print(f'== kick {ks:.2f} generated motions: window fails {100*float(a0.mean()):.2f}% rerun {100*float(a1.mean()):.2f}% | motion holds {100*float((a0.amax(1)==0).float().mean()):.1f}% | rerun kappa {kr:.3f}  s {el()}',flush=True)
        for b in (0,50,100,200):
            W=m*M; wi=torch.arange(K,device=D).repeat(W); mi=mid.repeat_interleave(K); st=(wi*S-b).clamp(min=0); f=C_.run(Q,mi,st,S+b,(ka.repeat_interleave(K,0),ks)); v=f[torch.arange(W*K,device=D),wi]; ok=~v.isnan(); l=torch.nan_to_num(v).view(m,M,K).amax(1); tp=float((l*a0).sum()); print(f'   burn-in {b/50:.0f} s: fails {100*float(l.mean()):.2f}% recall {tp/float(a0.sum()):.3f} precision {tp/max(1,float(l.sum())):.3f} kappa {kappa(a0,l):.3f} ({kappa(a0,l)/kr:.2f} of rerun) missing {int((~ok).sum())}  s {el()}',flush=True)
        q16=Q[:128]; mm=torch.arange(128,device=D).repeat_interleave(16); f=C_.run(q16,mm,torch.zeros(2048,dtype=torch.long,device=D),T-1,(ang(2048,5),ks)).view(128,16,K); p=f.mean(1); P=float(f.mean()); wv=float((p*(1-p)*16/15).mean()); print(f'   share of failure variance explained by the motion window {1-wv/(P*(1-P)):.3f}; windows failing in 0 / >=half of 16 kicks {float((p==0).float().mean()):.3f} / {float((p>=.5).float().mean()):.4f}  s {el()}',flush=True)
    print('JOB_OK')