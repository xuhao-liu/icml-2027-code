"""closed-loop and kinematic response of body-point error to reference perturbations, per channel and MDCT band"""
import time,numpy as np,torch
from lib import *
D='cuda:0'; B=mdct(D); T=300; W=int(__import__('sys').argv[1]) if len(__import__('sys').argv)>1 else 48; n=4096; sim=Sim(n); fk=sim.e.fk; g=torch.Generator(device=D).manual_seed(0)
q=windows('train.npz',W,T,1).to(D); c=q2c(q); x=inv(fwd(c,B),B); print('mdct roundtrip',float((x-c).abs().max())); qb=c2q(c); print('chart roundtrip rot',float((q2m(qb[...,3:7])[...,2,:]-q2m(q[...,3:7])[...,2,:]).abs().max()))
off=q2c(qb)-c; print('channel roundtrip',float(off.abs().max()))
t0=time.time(); ref=sim.run(qb); print('steps/s',round(n*T/(time.time()-t0))); y0=body(ref,fk); r0=body(qb,fk); fl=fell(ref,qb); print('windows',W,'completion',1-float(fl.float().mean()),'tracking RMS m',float(((y0-r0)[~fl][:,50:]**2).sum(-1).mean()**.5)); ok=~fl
rep=sim.run(qb); print('repeat run max diff',float((rep-ref).abs().max()),'body rms',float(((body(rep,fk)-y0)[ok][:,50:]**2).sum(-1).mean()**.5))
bands=[(0,2),(2,4),(4,8),(8,16),(16,32),(32,50)]; amp=torch.full((C,),.05,device=D); amp[29:31]=.03; amp[31]=.01
def pert(ch,b,scale):
    a=torch.zeros(W,T//N+1,N,C,device=D); lo,hi=bands[b]; a[:,:,lo:hi,ch]=torch.randn(W,T//N+1,hi-lo,device=D,generator=g); d=inv(a,B)[...,ch]; d=d/d[:,50:].pow(2).mean(1,keepdim=True).sqrt()*amp[ch]*scale; z=c.clone(); z[...,ch]+=d; return z
def sweep(chs,scale):
    G=np.zeros((len(chs),len(bands))); K=G.copy(); F=G.copy(); J=[(i,b) for i in range(len(chs)) for b in range(len(bands))]; per=n//W
    for s in range(0,len(J),per):
        P=J[s:s+per]; z=torch.cat([c2q(pert(chs[i],b,scale)) for i,b in P]); ex=sim.run(z,qb.repeat(len(P),1,1)); y=body(ex,fk).view(len(P),W,T,14,3); r=body(z,fk).view(len(P),W,T,14,3); f=fell(ex,qb.repeat(len(P),1,1)).view(len(P),W)
        for k,(i,b) in enumerate(P):
            o=ok&~f[k]; a2=float(amp[chs[i]]*scale)**2; G[i,b]=float(((y[k]-y0)[o][:,50:]**2).sum(-1).mean())/a2; K[i,b]=float(((r[k]-r0)[o][:,50:]**2).sum(-1).mean())/a2; F[i,b]=float(f[k][ok].float().mean())
    return G,K,F
R={}
for nm,s in (('full',1.),('half',.5)): R[nm]=sweep(list(range(C)),s); print(nm,'s',round(time.time()-t0),flush=True)
R['tiny']=sweep(list(range(C)),.002)
G,K,F=R['full']; fl_=np.median(R['tiny'][0]*(amp.cpu().numpy()[:,None]*.002)**2); print('floor energy m^2',fl_,'rms',fl_**.5); a_=amp.cpu().numpy()[:,None]**2; Graw=G; G=np.maximum(G-fl_/a_,.02*G); Gh_=np.maximum(R['half'][0]-4*fl_/a_,.02*G); names=[f'j{i}' for i in range(29)]+['x','y','z','yaw','pitch','roll']; np.set_printoptions(precision=3,suppress=True,linewidth=200)
print('bands Hz',[(a*.5,b*.5) for a,b in bands]); print('ratio closed-loop/kinematic response energy, mean over joints by band',np.median(G[:29]/np.maximum(K[:29],1e-9),0)); print('fall rate by band',F.mean(0)); print('half/full response ratio by band',(Gh_/G).mean(0)); 
for i in range(C): print(names[i],'closed',np.sqrt(G[i]),'kin',np.sqrt(K[i]))
np.savez('resp.npz',floor=fl_,Graw=Graw,G=G,K=K,F=F,Gh=R['half'][0],Gt=R['tiny'][0],bands=bands); print('JOB_OK')