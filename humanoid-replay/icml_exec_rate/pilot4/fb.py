"""thin feedback laws in place of the network (PROTOCOL.md)"""
import sys,time,json,numpy as np,torch
sys.path.insert(0,'/data/private/user8/opensource/icml_exec_rate/pilot1')
from lib import *
D='cuda:0'; T=1000; NZ=67; W=int(sys.argv[1]); KS=8; n=2048; torch.manual_seed(0); g=torch.Generator(device=D).manual_seed(3)
def clips(W,skip=0):
    O=[]
    for f in ('val.npz','ht640.npz'):
        z=np.load(L+f); m=z['n']; s=np.cumsum(m)-m; q=z['q']
        for i in np.flatnonzero(m>=T+5):
            x=q[s[i]:s[i]+T]; w,X,y,Z=x[:,3:7].T
            if np.abs(2*(w*y-X*Z)).max()<np.sin(np.pi/3): O.append(x)
    r=np.random.default_rng(0); r.shuffle(O); return torch.tensor(np.stack(O[skip:skip+W]).astype('f')).to(D)
e=E.Env(n,D,motions='val.npz',lim=2); e.train=False; fk=e.fk; ids=torch.arange(n,device=D)
def logR(R): # rotation vector of small-to-moderate rotations
    w=torch.stack((R[...,2,1]-R[...,1,2],R[...,0,2]-R[...,2,0],R[...,1,0]-R[...,0,1]),-1)/2; s=w.norm(dim=-1,keepdim=True).clamp(1e-9,1); c=((R[...,0,0]+R[...,1,1]+R[...,2,2]-1)/2).clamp(-1,1)[...,None]; return w/s*torch.atan2(s,c)
def dev(qp,qv,qn,vn):
    """deviation from the nominal state; base velocities compared in each body frame"""
    A,B=q2m(qp[:,3:7]),q2m(qn[:,3:7]); r=lambda R,v:torch.einsum('nij,ni->nj',R,v); return torch.cat((logR(B.transpose(1,2)@A),qp[:,7:]-qn[:,7:],r(A,qv[:,:3])-r(B,vn[:,:3]),qv[:,3:6]-vn[:,3:6],qv[:,6:]-vn[:,6:]),-1)
def kicks(m,seed,T=T,every=150,size=.4):
    h=torch.Generator(device=D).manual_seed(seed); a=torch.rand(m,T//every+1,device=D,generator=h)*2*np.pi; return torch.stack((a.cos(),a.sin()),-1)*size
@torch.no_grad()
def roll(Q,mid,act,push=None,noise=0.,rec=False,seed=0,every=150):
    """act(t) -> actions; returns fall flag per world (against the reference), states if rec"""
    m=len(mid); pad=torch.cat((mid,mid[:1].expand(n-m))); e.M=Mot(Q,fk,D); e.reset(ids,torch.ones(n,dtype=torch.long,device=D),pad); h=torch.Generator(device=D).manual_seed(seed); e.qp[:,7:]+=noise*torch.randn(n,29,device=D,generator=h); bad=torch.zeros(n,dtype=torch.bool,device=D); rq,rv,ra=[],[],[]
    for t in range(1,T-1):
        if t%50==0: torch.cuda.empty_cache()
        if push is not None and t%every==0: e.qv[:m,:2]+=push[:,t//every]
        e.sense(); a=act(t); 
        if rec: rq.append(e.qp[:m].clone()); rv.append(e.qv[:m].clone()); ra.append(a[:m].clone())
        e.physics(a); e.t+=1; r=e.M.q[e.at(0)]; Rz,Qz=q2m(e.qp[:,3:7])[:,2],q2m(r[:,3:7])[:,2]; bad|=~(((e.qp[:,2]-r[:,2]).abs()<.25)&((Rz*Qz).sum(-1)>np.cos(1.)))
    return (bad[:m],torch.stack(rq,1),torch.stack(rv,1),torch.stack(ra,1)) if rec else bad[:m]
full=lambda t:e.net(e.base(),e.C)
if __name__=='__main__':
    t0=time.time(); Q=clips(W+24); b,Nq,Nv,Na=roll(Q,torch.arange(len(Q),device=D),full,rec=True); k=torch.nonzero(~b)[:W,0]; Q,Nq,Nv,Na=Q[k],Nq[k],Nv[k],Na[k]; W=len(Q); print('clips completed without pushes',W,flush=True)
    mid=torch.arange(W,device=D).repeat_interleave(KS); push=kicks(W*KS,11); evalp=lambda act,s=5:roll(Q,mid,act,push,.02,seed=s); res={}
    def show(nm,f): c=1-f.float().view(W,KS).mean(1); bt=[float(c[torch.randint(W,(W,),device=D)].mean()) for _ in range(500)]; res[nm]=100*float(c.mean()); print(f'{nm:7s} completion {res[nm]:5.1f} [{100*np.percentile(bt,2.5):.1f},{100*np.percentile(bt,97.5):.1f}]  s {time.time()-t0:.0f}',flush=True)
    show('full',evalp(full)); pz=torch.zeros(n-W*KS,dtype=torch.long,device=D); wid=torch.cat((mid,pz)); show('open',evalp(lambda t:Na[wid,t-1])); 
    # regression data: perturbed runs of the full policy with other kicks, 256 per clip in blocks
    M=256; per=n//M; Kreg=torch.zeros(W,T-2,29,NZ,device=D); Sz=torch.zeros(W,T-2,NZ,device=D); info=[]
    for b0 in range(0,W,per):
        w=torch.arange(b0,min(W,b0+per),device=D); md=w.repeat_interleave(M); h=torch.Generator(device=D).manual_seed(100+b0); pu=kicks(len(md),200+b0)*torch.rand(len(md),T//150+1,1,device=D,generator=h)*1.25
        f,q1,v1,a1=roll(Q,md,full,pu,.02,rec=True,seed=50+b0)
        for j,k in enumerate(w.tolist()):
            s=slice(j*M,(j+1)*M); okk=torch.nonzero(~f[s])[:,0]; Zt=torch.stack([dev(q1[s][okk,t],v1[s][okk,t],Nq[k,t][None].expand(len(okk),-1),Nv[k,t][None].expand(len(okk),-1)) for t in range(T-2)]); At=a1[s][okk].transpose(0,1)-Na[k][:,None]
            c=Zt.transpose(1,2)@Zt/len(okk); x=Zt.transpose(1,2)@At/len(okk); ker=torch.tensor([.1,.2,.4,.2,.1],device=D); sm=lambda y:torch.nn.functional.conv1d(torch.nn.functional.pad(y.flatten(1).T[:,None],(2,2),mode='replicate'),ker[None,None])[:,0].T.view_as(y); c,x=sm(c),sm(x); Sz[k]=c.diagonal(dim1=1,dim2=2).sqrt(); sc=Sz[k].clamp(min=1e-4); cn=c/sc[:,:,None]/sc[:,None,:]; Kreg[k]=(torch.linalg.solve(cn+.02*torch.eye(NZ,device=D),x/sc[:,:,None])/sc[:,:,None]).transpose(1,2)
        torch.cuda.empty_cache()
    print('regression done',round(time.time()-t0),flush=True)
    # network derivative at the nominal state by central differences, nominal memory
    KJ=torch.zeros_like(Kreg); eps=torch.cat((torch.full((3,),.01),torch.full((29,),.01),torch.full((3,),.05),torch.full((3,),.05),torch.full((29,),.1))).to(D); B=2*NZ+1; pc=n//B
    def expm(w): a=w.norm(dim=-1,keepdim=True).clamp(min=1e-9); return torch.cat((torch.cos(a/2),torch.sin(a/2)*w/a),-1)
    def qmul(a,b): return torch.stack((a[...,0]*b[...,0]-(a[...,1:]*b[...,1:]).sum(-1),*(a[...,:1]*b[...,1:]+b[...,:1]*a[...,1:]+torch.cross(a[...,1:],b[...,1:],dim=-1)).unbind(-1)),-1)
    dz=torch.cat((torch.zeros(1,NZ,device=D),torch.diag(eps),-torch.diag(eps)))
    with torch.no_grad():
        for b0 in range(0,W,pc):
            w=torch.arange(b0,min(W,b0+pc),device=D); m=len(w)*B; md=w.repeat_interleave(B); pd=torch.cat((md,md[:1].expand(n-m))); d_=dz.repeat(len(w),1); e.M=Mot(Q,fk,D); e.reset(ids,torch.ones(n,dtype=torch.long,device=D),pd); C={k:v.clone() for k,v in e.C.items()}; last=torch.zeros(n,29,device=D)
            for t in range(1,T-1):
                if t%50==0: torch.cuda.empty_cache()
                q,v=Nq[pd,t-1].clone(),Nv[pd,t-1].clone(); R0=q2m(q[:m,3:7]); q[:m,3:7]=qmul(q[:m,3:7],expm(d_[:,:3])); q[:m,7:]+=d_[:,3:32]; R1=q2m(q[:m,3:7]); vb=torch.einsum('nij,ni->nj',R0,v[:m,:3])+d_[:,32:35]; v[:m,:3]=torch.einsum('nij,nj->ni',R1,vb); v[:m,3:6]+=d_[:,35:38]; v[:m,6:]+=d_[:,38:]
                e.qp[:]=q; e.qv[:]=v; e.last=last; e.sense(); C1={k:c.clone() for k,c in C.items()}; a=e.net(e.base(),C1)[:m].view(len(w),B,29); KJ[w,t-1]=((a[:,1:NZ+1]-a[:,NZ+1:])/(2*eps[None,:,None])).transpose(1,2); nom=torch.arange(len(w),device=D)*B; src=torch.cat((nom.repeat_interleave(B),nom[:1].expand(n-m))); C={k:c[src] for k,c in C1.items()}; last=a[:,0].repeat_interleave(B,0); last=torch.cat((last,last[:1].expand(n-m,-1))); e.t+=1
    print('derivative done',round(time.time()-t0),flush=True); torch.save(dict(Q=Q.cpu(),Nq=Nq.cpu(),Nv=Nv.cpu(),Na=Na.cpu(),KJ=KJ.half().cpu(),KR=Kreg.half().cpu(),Sz=Sz.cpu()),'fb.pt')
    lim=6*Sz.clamp(min=1e-3)
    def law(K):
        def f(t): z=dev(e.qp,e.qv,Nq[wid,t-1],Nv[wid,t-1]); z=torch.nan_to_num(z); z=torch.maximum(torch.minimum(z,lim[wid,t-1]),-lim[wid,t-1]); return Na[wid,t-1]+torch.einsum('nij,nj->ni',K[wid,t-1],z)
        return f
    for nm,K in (('R',Kreg),('J',KJ)):
        S=Sz.clamp(min=1e-4); U,s,V=torch.linalg.svd((K*S[:,:,None]*e.net_scale if hasattr(e,'net_scale') else K*S[:,:,None]).flatten(0,1),full_matrices=False)
        print(nm,'share of feedback action variance in the first 1,2,3,4,6,8,12 directions',(s.pow(2).cumsum(-1)/s.pow(2).sum(-1,keepdim=True)).mean(0)[[0,1,2,3,5,7,11]].cpu().numpy().round(2))
        for r in (29,12,8,6,4,3,2,1): Kr=((U[:,:,:r]*s[:,None,:r])@V[:,:r]).view(W,T-2,29,NZ)/S[:,:,None]; show(f'{nm}-{r}',evalp(law(Kr)))
    json.dump(res,open('fb.json','w')); print('JOB_OK')