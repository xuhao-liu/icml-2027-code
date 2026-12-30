"""why is the command of the search good? its predicted effect under several response estimates against its real effect; and how its joint edits relate to the joint tracking error
usage: pb.py ids command.pt net ..."""
import sys; A=sys.argv; sys.argv=['x']; from core2 import *; sys.argv=A
ids=[int(v) for v in A[1].split(',')]; Q=other(os.environ['SRC'],0,20,1500); Q=ema(Q) if HG else Q; Q=Q[ids]; m=len(Q); M=16; clip=torch.arange(m,device=D); Us=torch.load(A[2])['U'].to(D)[ids]
rm=lambda v:100*float(v.square().sum(-1).mean().sqrt()); sl=lambda a,b:float((a*b).sum()/(b*b).sum()); r2=lambda a,b:1-float((a-b).square().sum()/a.square().sum())
def comp(e): x=(e.reshape(*e.shape[:-1],10,14,3)/SQ); p=x[...,4,:,:2].mean(-2); s=x.clone(); s[...,:2]-=x[...,:2].mean(-2,keepdim=True); return p,s
E=Ed(Q,A[3]); W,G=E.W,E.G; Us=Us[:,:G]; hh=E.h; o1=TTC(1)
def go(U,seed): R=E.sims(clip.repeat_interleave(M),U.repeat_interleave(M,0),seed); e,o,c=E.lin(R,(clip*M)[:,None].expand(-1,W),M,hh); return R,e.mean(1),o.mean(1),c
R0,e0,o0,c0=go(0*Us,5); q0=R0['q'].view(m,M,-1,36).mean(1)
V={'full':Us,'joints':Us*torch.tensor([0.]*6+[1.]*29,device=D),'pelvis':Us*torch.tensor([1.]*6+[0.]*29,device=D),'joints half':.5*Us*torch.tensor([0.]*6+[1.]*29,device=D)}
S=Us.clone()/SC_; sm=lambda x:torch.nn.functional.avg_pool1d(torch.nn.functional.pad(x.transpose(1,2),(2,2),mode='replicate'),5,1).transpose(1,2); V['joints smooth']=torch.cat((0*Us[...,:6],(sm(S)*SC_)[...,6:]),-1); V['joints rough']=V['joints']-V['joints smooth']
for nm,U in V.items():
    R,e,o,c=go(U,6); good=(R0['badw'].view(m,M,W).mean(1)==0)&(R['badw'].view(m,M,W).mean(1)==0); dp,ds=comp((e-e0)[good]); s0,s1=comp(e0[good])[1],comp(e[good])[1]; print(f'{nm:14s} edit rms joints {float((U/SC_)[...,6:].square().mean().sqrt()):.2f} | glob {float(R["glob"].log().mean().exp()):.1f} loc {float(R["loc"].log().mean().exp()):.2f} (unedited {float(R0["glob"].log().mean().exp()):.1f} {float(R0["loc"].log().mean().exp()):.2f}) | shape of the mean error {rm(s0):.2f} -> {rm(s1):.2f}',flush=True)
    for net in A[3:]:
        E2=Ed(Q,net); A_=E2.response(c0,clip); f=E.feats((c['Um']-c0['Um'])/SC_,hh)[:, :, None]; de=(f@A_)[:,:,0]; pp,ps=comp(de[good]); sp=comp((e0+de)[good])[1]; print(f'      {net:24s} predicted shape {rm(sp):.2f}; shape change slope {sl(ds,ps):.2f} r2 {r2(ds,ps):.2f}; pelvis slope {sl(dp,pp):.2f} r2 {r2(dp,pp):.2f}',flush=True)
# joint edits of the search against the tracking error of the unedited replays at the same knot and around
k=slice(2,-6); err=(Q[:,::10,7:][:, :q0.shape[1]]-q0[:,:,7:])[:,:150]; ed=Us[:,:150,6:]; print('regression of the joint edit on the joint error (reference - executed) at lag -1,0,+1 knots, per joint: slope at 0 and explained share')
for lag in (-1,0,1): a=ed[:,3:140].flatten(0,1); b=err[:,3+lag:140+lag].flatten(0,1); print(lag,'slope',' '.join(f'{float((a[:,j]*b[:,j]).sum()/(b[:,j]**2).sum()):.2f}' for j in range(29)),'| corr',' '.join(f'{float(torch.corrcoef(torch.stack((a[:,j],b[:,j])))[0,1]):.2f}' for j in range(29)))
