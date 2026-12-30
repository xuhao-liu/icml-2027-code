"""parallel search that knows the learned response: in every window the Gaussian proposal lives in the nd leading response directions (left singular vectors of the response at the current state), standard deviation s0*(l_i/mean l)^(tau/2) along direction i in the first pass, times grow; cross-entropy refit of mean and deviation per direction (as the parallel search does per coordinate, floor 10%); windows merged as there. no error trajectory is used."""
from rj import *
@torch.no_grad()
def icem(o1,oN,Q,p,rp,N,nd,s0,tau=0.,warm=6):
    w1=Win(o1,Q,1); w=Win(oN,Q,N); n=w1.m*w1.W; ar=torch.arange(n,device=D); lf=torch.where(w1.t0==0,ar,ar-1); U=torch.zeros(w1.m,w1.G,35,device=D); z1=torch.zeros(n,1,w1.k,35,device=D); f=w1.t0==0; ne=min(9,max(2,round(9*N/40))); sd=None; sh=[]
    def half(k): w1.H=20; [w1.run(U,z1) for _ in range(k)]; w1.H=40
    def Zw(x): return rotxy(torch.cat((torch.zeros(n,x.shape[1],35,device=D),x),2).view(n,x.shape[1],w1.k,35),w1.h,True)*SC_
    half(warm)
    for it in range(p):
        if it: half(1)
        S0=w1.S; q,v=S0['qp'][lf].clone(),S0['qv'][lf].clone(); q[f]=Q[:,0]; v[f]=0.; A=rp(ctx(o1,Q,U,w1.mw,w1.t0,q,v))[:,105:245]; l,V=torch.linalg.eigh(A@A.transpose(1,2)); l=l.flip(1)[:,:nd]; V=V.flip(2)[:,:,:nd]
        if sd is None: sd=s0*(l/l.mean(1,keepdim=True))**(tau/2); lo=.1*sd
        z=torch.randn(n,N,nd,device=D,generator=oN.g)*sd[:,None]; z[:,0]=0.; w.S=sub(S0,ar.repeat_interleave(N)); _,E=runx(w,U,Zw(z@V.transpose(1,2))); j=torch.nan_to_num((E*WV.sqrt()).square().sum(2),nan=9e9); i=j.topk(ne,1,largest=False).indices; e=torch.gather(z,1,i[:,:,None].expand(-1,-1,nd)); a=e.mean(1); sd=torch.maximum(e.std(1,unbiased=False),lo); w1.S=S0
        U=w1.own(U,U[w1.mw[:,None],w1.kn]+Zw((a[:,None]@V.transpose(1,2)))[:,0]); sh.append(round(float((j.min(1).values/j[:,0]).median()),3))
    print('   best score over score without a new edit, by pass',sh,flush=True); return U
