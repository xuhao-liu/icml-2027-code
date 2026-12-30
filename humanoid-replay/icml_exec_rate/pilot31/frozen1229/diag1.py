"""how well does the linear model predict whole replays? diag1.py first m T resp scale..."""
from wr import *
from dim_src import other
first,m,T=map(int,sys.argv[1:4]); HG=os.environ.get('TRK')=='h'
if HG:
    from hg import HTTC,ema
    TTC=HTTC
Q=other(os.environ['SRC'],first,m,T); Q=ema(Q) if HG else Q; g,gy=(.25,0.) if HG else (.8,.3); rp=JR(sys.argv[4]); G=T//KN+6; W=len(range(0,T-1,20)); N=8
o=TTC(m*N); o1=TTC(m*W); h=head(Q[:,20*torch.arange(W,device=D)]); mid=torch.arange(m,device=D).repeat_interleave(N); gen=torch.Generator(device=D).manual_seed(3)
R0=sim(o,Q,mid,torch.zeros(m*N,G,35,device=D),g,gy,5); print('unedited glob',R0['glob'].view(m,N).mean(1).tolist(),'loc',R0['loc'].view(m,N).mean(1).tolist(),'bad',R0['bad'].mean().item())
o0=R0['off'].view(m,N,-1,2); print('replay sd of offset cm',(o0.std(1).square().sum(-1).mean(1).sqrt()*100).tolist()); c=pick(R0,torch.arange(m,device=D)*N); t=time.time(); A=rp(ctxs(o1,Q,c,W)).view(m,W,280,420); JO=[jac(A[i],h[i],R0['sat'].view(m,N,-1,2)[i].mean(0).round(),G,g) for i in range(m)]; torch.cuda.synchronize(); print('jacobians s',time.time()-t)
f=lambda R:winerr(R['E'],R['off'],h[mid])
kw=2*torch.arange(W,device=D); e0,ok=f(R0); e0=(e0*SQ).view(m,N,W,420).mean(1); o0=o0.mean(1)[:,kw]
r2=lambda y,p:float(1-(y-p).square().sum()/y.square().sum()); sl=lambda y,p:float((y*p).sum()/p.square().sum())
for s in map(float,sys.argv[5:]):
    Z=s*torch.randn(m*N,G,35,device=D,generator=gen); R=sim(o,Q,mid,Z*SC_,g,gy,5); e=(f(R)[0]*SQ).view(m,N,W,420); off=R['off'].view(m,N,-1,2)[:,:,kw]
    pe=torch.stack([torch.einsum('wij,nj->nwi',JO[i][0],Z.view(m,N,-1)[i]) for i in range(m)]); po=torch.stack([torch.einsum('wij,nj->nwi',JO[i][1],Z.view(m,N,-1)[i]) for i in range(m)]); w=ok[:,:,None].expand(-1,-1,42).reshape(W,420)
    good=(R['bad'].view(m,N)==0).float()[:,:,None,None]; de=(e-e0[:,None])*w*good; do=(off-o0[:,None])*good; pe=pe*w*good; po=po*good; di=do[:,:,1:]-do[:,:,:-1]; pi=po[:,:,1:]-po[:,:,:-1]
    print(f'scale {s}: error vectors R2 {r2(de,pe):.3f} slope {sl(de,pe):.2f} | offsets R2 {r2(do,po):.3f} slope {sl(do,po):.2f} rms {float(do.square().mean().sqrt())*100:.1f} cm pred {float(po.square().mean().sqrt())*100:.1f} | increments R2 {r2(di,pi):.3f} slope {sl(di,pi):.2f} | falls {float(R["bad"].mean()):.2f}',flush=True)
    for i in range(m): print('   clip',i,'win-err R2 %.3f slope %.2f | offs R2 %.3f slope %.2f | incr R2 %.3f slope %.2f'%(r2(de[i],pe[i]),sl(de[i],pe[i]),r2(do[i],po[i]),sl(do[i],po[i]),r2(di[i],pi[i]),sl(di[i],pi[i])),'median-window R2 %.3f'%float((1-(de[i]-pe[i]).square().sum((0,2))/de[i].square().sum((0,2))).median()),'first 5 s offs R2 %.3f'%r2(do[i][:,:12],po[i][:,:12]),'replays differ (noise share) %.3f'%float(((f(R0)[0]*SQ).view(m,N,W,420)[i]-e0[i][None]).square().sum()/de[i].square().sum()),flush=True)
    ue=(R['U']-c['U'][mid]).view(m,N,G,35)[:,:,kw,:2]; rel=(do-ue*good)[:,:,:-1]; y=di-pi; print('   slope of the unexplained increment on offset from the command',round(float((rel*y).sum()/rel.square().sum()),3),'R2',round(float((rel*y).sum()**2/rel.square().sum()/y.square().sum()),3))
print('JOB_OK')