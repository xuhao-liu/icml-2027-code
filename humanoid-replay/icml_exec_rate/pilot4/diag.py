"""is the linear law wrong, or is the code wrong? one-step fit on held-out kicks, then closed loop with smaller disturbances"""
import sys; sys.argv=['fb.py','64']
from fb import *
Z=torch.load('fb.pt'); Q,Nq,Nv,Na=[Z[k].to(D) for k in ('Q','Nq','Nv','Na')]; KJ,KR=Z['KJ'].to(D).float(),Z['KR'].to(D).float(); Sz=Z['Sz'].to(D); W=len(Q); mid=torch.arange(W,device=D).repeat_interleave(KS); wid=torch.cat((mid,torch.zeros(n-W*KS,dtype=torch.long,device=D))); lim=6*Sz.clamp(min=1e-3)
with torch.no_grad():
    f,q,v,a=roll(Q,mid,full,kicks(W*KS,11),.02,rec=True,seed=5); print('full',100*(1-f.float().mean().item()))
    num={k:torch.zeros(4,device=D) for k in ('R','J')}; den=torch.zeros(4,device=D); cnt=torch.zeros(4,device=D)
    for t in range(5,T-2):
        z=dev(q[:,t],v[:,t],Nq[mid,t],Nv[mid,t]); da=a[:,t]-Na[mid,t]; m=(z[:,32:38]**2).mean(-1).sqrt(); b=torch.bucketize(m,torch.tensor([.05,.15,.4],device=D)); den.index_add_(0,b,(da**2).sum(-1)); cnt.index_add_(0,b,torch.ones_like(m))
        for k,K in (('R',KR),('J',KJ)): num[k].index_add_(0,b,((da-torch.einsum('nij,nj->ni',K[mid,t],z))**2).sum(-1))
    print('share of steps by base velocity error <.05 .15 .4 more',(cnt/cnt.sum()).cpu().numpy().round(2))
    for k in num: print(k,'unexplained share of action deviation',(num[k]/den).cpu().numpy().round(2),'all',round(float(num[k].sum()/den.sum()),2))
    def law(K,al=1.):
        def g(t): z=torch.nan_to_num(dev(e.qp,e.qv,Nq[wid,t-1],Nv[wid,t-1])); z=torch.maximum(torch.minimum(z,lim[wid,t-1]),-lim[wid,t-1]); return Na[wid,t-1]+al*torch.einsum('nij,nj->ni',K[wid,t-1],z)
        return g
    def life(act,size,noise):
        L=torch.full((W*KS,),T,device=D); al=torch.ones(W*KS,dtype=torch.bool,device=D); 
        def g(t):
            r=Q[mid,t]; ok=((e.qp[:W*KS,2]-r[:,2]).abs()<.25)&((q2m(e.qp[:W*KS,3:7])[:,2]*q2m(r[:,3:7])[:,2]).sum(-1)>np.cos(1.)); new=al&~ok; L[new]=t; al.logical_and_(ok); return act(t)
        roll(Q,mid,g,kicks(W*KS,11,size=size),noise,seed=5); x=L.float()*.02; return f'completion {100*al.float().mean().item():5.1f} median time to fall {x.median().item():5.1f} s'
    for size,noise in ((0.,0.),(0.,.02),(.2,.02),(.4,.02)):
        for nm,ac in (('open',lambda t:Na[wid,t-1]),('R',law(KR)),('J',law(KJ)),('J x.5',law(KJ,.5))): print(f'kick {size} noise {noise} {nm:6s}',life(ac,size,noise),flush=True)
print('JOB_OK')