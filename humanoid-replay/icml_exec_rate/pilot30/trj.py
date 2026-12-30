"""per-window editor that uses the whole error trajectory; windows merged as in the parallel CEM, no joint solve, no offset term."""
from rj import *
@torch.no_grad()
def trj(o1,Q,p,rp,LAM=3e-4,warm=6):
    w1=Win(o1,Q,1); n=w1.m*w1.W; ar=torch.arange(n,device=D); lf=torch.where(w1.t0==0,ar,ar-1); U=torch.zeros(w1.m,w1.G,35,device=D); z1=torch.zeros(n,1,w1.k,35,device=D); f=w1.t0==0
    def half(k): w1.H=20; [w1.run(U,z1) for _ in range(k)]; w1.H=40
    half(warm); sh=[]
    def Zw(x): return rotxy(torch.cat((torch.zeros(n,x.shape[1],35,device=D),x),2).view(n,x.shape[1],w1.k,35),w1.h,True)*SC_
    for it in range(p):
        if it: half(1)
        S0=w1.S; _,E=runx(w1,U,z1); S1=w1.S; e=E[:,0]*WV.sqrt(); q,v=S0['qp'][lf].clone(),S0['qv'][lf].clone(); q[f]=Q[:,0]; v[f]=0.; A=rp(ctx(o1,Q,U,w1.mw,w1.t0,q,v))[:,105:245]
        l,V=torch.linalg.eigh(A@A.transpose(1,2)); l=l.flip(1); V=V.flip(2); g=(V.transpose(1,2)@(A@e[:,:,None]))[:,:,0]; x=-(V@(g/(l+LAM))[:,:,None]).transpose(1,2); w1.S=dict(S0); _,Ef=runx(w1,U,Zw(x)); w1.S=S1
        al=torch.cat((torch.zeros_like(x),x),1); sa=torch.cat((e.square().sum(1)[:,None],(Ef*WV.sqrt()).square().sum(2)),1); sa=torch.nan_to_num(sa,nan=9e9); j=sa.argmin(1); sh.append([float((j==0).float().mean()),float((j==1).float().mean())]); U=w1.own(U,U[w1.mw[:,None],w1.kn]+Zw(al[ar,j][:,None])[:,0])
    print('   kept by pass: no edit / step',[[round(v,2) for v in a] for a in sh],flush=True); return U
