"""iterative learning control on whole executions: every knot moves against the error of its own coordinate, sh knots later. M copies are averaged. usage: ilc.py first m T out iters M setting ...   setting: kj=.3,kr=.3,kh=0,sh=1,dec=0   (kj joints, kr height and rotation, kh horizontal; dec: gain factor per iteration)"""
import sys; A=sys.argv; sys.argv=['x']; from core5 import *; sys.argv=A
def rv(q,r): # rotation error of q against r as a vector (world), small-angle convention of the command: roll, pitch, yaw
    a,b=q2m(q),q2m(r); E=a@b.transpose(-1,-2); return torch.stack((E[...,2,1]-E[...,1,2],E[...,0,2]-E[...,2,0],E[...,1,0]-E[...,0,1]),-1)/2
@torch.no_grad()
def ilc(E,it,M,P,seed=500,U0=None):
    a=len(P); m,G=E.m,E.G; am=a*m; clip=torch.arange(m,device=D).repeat(a); col=lambda k,d:torch.tensor([float(p.get(k,d)) for p in P],device=D).repeat_interleave(m); U=torch.zeros(am,G,35,device=D) if U0 is None else U0.clone(); best=torch.full((am,),9e9,device=D); UB=U.clone(); K=(E.T-1)//KN; kn=torch.arange(G,device=D); kj,kr,kh,dec=col('kj',.3),col('kr',.3),col('kh',0.),col('dec',1.); sh=col('sh',1).long(); info=[]
    gain=torch.cat((kh[:,None].expand(-1,2),kr[:,None].expand(-1,4),kj[:,None].expand(-1,29)),1)
    for i in range(it+1):
        R=E.sims(clip.repeat_interleave(M),U.repeat_interleave(M,0),seed+i); s_=E.wsc(R).view(am,M).mean(1); b=s_<best; best=torch.where(b,s_,best); UB=torch.where(b[:,None,None],U,UB); info.append(R['glob'].view(a,m,M).mean(2).log().mean(1).exp().tolist())
        if i==it: break
        q=R['q'].view(am,M,-1,36); r=E.Q[clip][:,(torch.arange(q.shape[2],device=D)*KN).clamp(max=E.T-1)]; r4=r[:,None].expand(-1,M,-1,-1); e=torch.cat((q[...,:3]-r4[...,:3],rv(q[...,3:7],r4[...,3:7]),q[...,7:]-r4[...,7:]),-1).mean(1).clamp(-.5,.5); j=(kn[None]+sh[:,None]).clamp(max=e.shape[1]-1); d=e[torch.arange(am,device=D)[:,None],j]; ok=1-R['bad'].view(am,M).mean(1); U=U-(gain*(dec**i)[:,None]*ok[:,None])[:,None]*d
    for x in range(a): print('  ',P[x],' '.join(f'{v[x]:.1f}' for v in info),flush=True)
    return U.view(a,m,G,35),UB.view(a,m,G,35)
if __name__=='__main__':
    f,m,T=map(int,A[1:4]); out=A[4]; it,M=map(int,A[5:7]); S=A[7:]; Q=other(os.environ['SRC'],f,m,T); Q=ema(Q) if HG else Q; E=Ed(Q,None); f_=out+'.json'; R_=json.load(open(f_)) if os.path.exists(f_) else {}; B=int(os.environ.get('AB','4')); u0=os.environ.get('U0F')
    for i in range(0,len(S),B):
        P=[dict(q.split('=') for q in x.split(',')) for x in S[i:i+B]]; a=len(P); CNT[0]=0; t=sync(); U0=torch.load(u0)[os.environ['U0K'].replace('_',' ')].to(D).float().repeat(a,1,1) if u0 else None; U,UB=ilc(E,it,M,P,U0=U0); t=sync()-t; E.OO.clear(); torch.cuda.empty_cache(); st=CNT[0]; nm=[f'ilc {it} {M}: {x}{y}' for x in S[i:i+B] for y in (' last',' best')]; R_.update(judge(Q,nm,torch.stack((U,UB),1).flatten(0,1),[t/a]*2*a,[st/a]*2*a,int(os.environ.get('RP','16')))); json.dump(R_,open(f_,'w'))
    print('JOB_OK')
