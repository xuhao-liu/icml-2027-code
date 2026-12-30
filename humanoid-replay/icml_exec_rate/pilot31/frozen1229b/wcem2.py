"""cross-entropy search on whole replays without resets, with the run-time feedback of the judge: the search rival of the editor that reads the same replays but only their scores.
Every window owns two knots; proposal = Gaussian with own mean and deviation per direction in the nd leading response directions of these knots (basis from the unedited replay; nd=70: all directions; basis=0: knot coordinates).
el=m: elites by the score of the whole motion; el=w: every window refits on the replays with the best score of itself and the next window.
usage: wcem.py first m T out resp "iters N" setting ...     setting: el=w,s=.4,nd=40,fr=.2,sm=0,tau=.5"""
import sys; A=sys.argv; sys.argv=['x']; from core4 import *; sys.argv=A
@torch.no_grad()
def search(E,it,N,P,seed=300,every=0):
    a=len(P); m,W,G=E.m,E.W,E.G; am=a*m; clip=torch.arange(m,device=D).repeat(a); hh=E.h[clip]; gen=torch.Generator(device=D).manual_seed(seed); R=E.sims(torch.arange(m,device=D),torch.zeros(m,G,35,device=D),seed); e,o,c=E.lin(R,torch.arange(m,device=D)[:,None].expand(-1,W),1,E.h); V=torch.zeros(m,W,70,70,device=D); l=torch.zeros(m,W,70,device=D)
    for x in range(0,m,10):
        ix=torch.arange(x,min(x+10,m),device=D); B=E.response({k:v[ix] for k,v in c.items()},ix)[:,:,105:175]; l_,V_=torch.linalg.eigh(B@B.transpose(2,3)); l[ix]=l_.flip(2); V[ix]=V_.flip(3)
    V,l=V.repeat(a,1,1,1),l.repeat(a,1,1); nd=[int(p.get('nd',40)) for p in P]; msk=torch.stack([(torch.arange(70,device=D)<n).float() for n in nd]).repeat_interleave(m,0)[:,None]; col=lambda k,d:torch.tensor([float(p.get(k,d)) for p in P],device=D).repeat_interleave(m)
    ids=torch.tensor([p.get('basis','1')=='0' for p in P],device=D).repeat_interleave(m); V[ids]=torch.eye(70,device=D); lm=(l*msk).sum(2,keepdim=True)/msk.sum(2,keepdim=True); sd0=col('s',.4)[:,None,None]*torch.where(ids[:,None,None],torch.ones_like(l),(l/lm).clamp(min=1e-6)**(col('tau',0.)[:,None,None]/2))*msk; sd=sd0.clone(); mu=torch.zeros_like(sd); kn=2*torch.arange(W,device=D)[:,None]+torch.tensor([1,2],device=D); Rh=E.L.heads(hh); ar=torch.arange(am,device=D)
    def U_(z): # z [am,n,W,70] -> knots, world axes, m/rad
        x=torch.einsum('cwij,cnwj->cnwi',V,z).view(am,z.shape[1],W,2,35).clone(); x[...,:2]=torch.einsum('cwab,cnwka->cnwkb',Rh,x[...,:2].clone()); u=torch.zeros(am,z.shape[1],G,35,device=D); u[:,:,kn]=x; return u*SC_
    best=torch.full((am,),9e9,device=D); UB=torch.zeros(am,G,35,device=D); info=[]; SN=[]; snap=[int(x) for x in os.environ.get('SNAP',str(it)).split(',')]
    for i in range(it):
        z=mu[:,None]+sd[:,None]*torch.randn(am,N,W,70,device=D,generator=gen); z[:,0]=mu; U=U_(z); R=E.sims(clip.repeat_interleave(N),U.flatten(0,1),seed+1+i); tot=E.wsc(R).view(am,N); sw=E.wsw(R).view(am,N,W); w2=sw+torch.cat((sw[:,:,1:],sw[:,:,-1:]),2); j=torch.stack([w2[q] if P[q//m].get('el','w')=='w' else tot[q][:,None].expand(-1,W) for q in range(am)])
        v,k=tot.min(1); u=U[ar,k]; kb=v<best; best=torch.where(kb,v,best); UB=torch.where(kb[:,None,None],u,UB); ne=max(2,round(N*float(P[0].get('fr',.2)))); ie=j.topk(ne,1,largest=False).indices; el=torch.gather(z,1,ie[...,None].expand(-1,-1,-1,70)); sm=col('sm',0.)[:,None,None]; mu=sm*mu+(1-sm)*el.mean(1); sd=torch.maximum(sm*sd+(1-sm)*el.std(1,unbiased=False),.1*sd0); SN+=[(i+1,UB.clone())] if i+1 in snap else []; info.append(R['glob'].view(a,m,N)[:,:,0].log().mean(1).exp().tolist())
    for q in range(a): print('  ',P[q],' '.join(f'{x[q]:.1f}' for x in info),flush=True)
    return [(k,u.view(a,m,G,35)) for k,u in SN]
if __name__=='__main__':
    first,m,T=map(int,A[1:4]); out,resp=A[4],A[5]; it,N=map(int,A[6].split()); S=A[7:]; Q=other(os.environ['SRC'],first,m,T); Q=ema(Q) if HG else Q; m=len(Q); E=Ed(Q,resp); f_=out+'.json'; R_=json.load(open(f_)) if os.path.exists(f_) else {}; B=int(os.environ.get('AB','2'))
    for i in range(0,len(S),B):
        P=[dict(q.split('=') for q in x.split(',')) for x in S[i:i+B]]; a=len(P); CNT[0]=0; t=sync(); SN=search(E,it,N,P); t=sync()-t; E.OO.clear(); torch.cuda.empty_cache()
        for k,u in SN: R_.update(judge(Q,[f'cem {k} {N}: {x}' for x in S[i:i+B]],u,[t/a*k/it]*a,[(k*N+1)*20*m*E.W]*a,int(os.environ.get('RP','16')))); json.dump(R_,open(f_,'w')); 
        if os.environ.get('SAVE'): torch.save({f'cem {k} {N}: {x}':u[j].half().cpu() for k,u in SN for j,x in enumerate(S[i:i+B])},f'{out}_{i}.pt')
    print('JOB_OK')