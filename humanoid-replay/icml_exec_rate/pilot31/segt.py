import sys; from edit import *
Q=other(os.environ['SRC'],0,6,600); Q=ema(Q) if HG else Q; E=Editor(Q,None); m,G,W=E.m,E.G,E.W; ar=torch.arange(m,device=D); E.clip=ar; E.kcount=len(range(0,E.T-1,KN)); U=.0*torch.randn(m,G,35,device=D)*SC_; Sg=5
R=E.sims(ar,U,1,noise=0.,hold=ar); ST=E.states(R,Sg,m); kb=2*-(-W//Sg)*torch.arange(Sg,device=D); F0=R['Fb']; F0=torch.cat((F0,F0[:,-1:].expand(-1,4,-1)),1); ST['p0'],ST['p1'],ST['p2']=F0[:,kb],F0[:,kb+1]-F0[:,kb],F0[:,kb+2]-F0[:,kb+1]; ST['p1'][:,0]=0.; ST['p2'][:,0]=0.
o=R['off'][:,E.L.kw]; tg=o[:,(kb//2).clamp(max=W-1)]
P,end,bp=E.pieces(m,U,ar,Sg,ST,tg,1,noise=0.)
print('glob',R['glob'].tolist(),P['glob'].tolist()); print('loc',R['loc'].tolist(),P['loc'].tolist())
for k in ('off','q','v','U','Fb','sat','E','badw'):
    a,b=R[k],P[k]; print(k,a.shape,b.shape); n=min(a.shape[1],b.shape[1]); d=(a[:,:n]-b[:,:n]).abs().flatten(2).amax(2) if a.dim()>2 else (a[:,:n]-b[:,:n]).abs(); print([round(float(x),4) for x in d.mean(0)][:64])
