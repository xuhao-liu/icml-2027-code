"""can the response of every window be learned from a few dithered whole replays? held-out explained variance per window of the start-reset error, split into pelvis displacement and shape
usage: rr.py first m resp command.pt|0 replays"""
import sys; A=sys.argv; sys.argv=['x']; from core import *; sys.argv=A
first,m=int(A[1]),int(A[2]); resp=A[3]; N=int(A[5]); Q=other(os.environ['SRC'],first,m,1500); Q=ema(Q) if HG else Q; m=len(Q); E=Ed(Q,resp); W,G=E.W,E.G; U0=torch.zeros(m,G,35,device=D) if A[4]=='0' else torch.load(A[4])['U'].to(D)[:m,:G]
clip=torch.arange(m,device=D); hh=E.h; gen=torch.Generator(device=D).manual_seed(1)
def parts(d): x=(d.reshape(*d.shape[:-1],10,14,3)/SQ); p=x[...,4,:,:2].mean(-2); s=x.clone(); s[...,:2]-=x[...,:2].mean(-2,keepdim=True); return dict(all=d,pelvis=p,shape=(s*SQ).flatten(-3))
for sg,grp in ((.5,'xy'),(1.5,'xy'),(.3,'all'),(0.,'none')):
    X=sg*torch.randn(m,N,G,35,device=D,generator=gen)
    if grp=='xy': X[...,2:]=0
    R=E.sims(clip.repeat_interleave(N),(U0[:,None]+X*SC_).flatten(0,1),5); e=E.allerr(R,hh,m).transpose(1,2); ok=(1-R['badw'].view(m,N,W)).transpose(1,2)[...,None]; c=E.lin(R,(clip*N)[:,None].expand(-1,W),1,hh)[2]; A_=E.response(c,clip); f=E.feats(((R['U'].view(m,N,G,35)-c['U'][:,None])/SC_).flatten(0,1),hh.repeat_interleave(N,0)).view(m,N,W,280).transpose(1,2); print(f'dither {sg} {grp}: falls {100*float(R["bad"].mean()):.0f}% glob {float(R["glob"].log().mean().exp()):.1f}')
    n1=N*3//4; good=ok[:,:,:,0].sum(2)>N*.7; f,e,ok,A_=f[good],e[good],ok[good],A_[good]; w=ok.clone(); w[:,n1:]=0; ctr=lambda x:(x-(x*w).sum(1,keepdim=True)/w.sum(1,keepdim=True).clamp(min=1))*ok; f,e=ctr(f),ctr(e); P0=f@A_; P={'net':P0,'zero':0*P0}
    for k in (8,24,n1):
        for up in (3.,30.,300.):
            F=f[:,:k]; K=F@F.transpose(1,2)+up*torch.eye(k,device=D); P[f'net+{k},{up:g}']=P0+f@(F.transpose(1,2)@torch.linalg.solve(K,(e-P0)[:,:k]))
    a=parts(e[:,n1:]); print('   rms change of the pelvis displacement over 0.4 s',round(100*float(a['pelvis'].square().sum(-1).mean().sqrt()),2),'cm')
    for k,p in P.items(): q_=parts(p[:,n1:]); r=[(1-(a[z]-q_[z]).square().sum((1,2))/a[z].square().sum((1,2)).clamp(min=1e-9)) for z in a]; print(f'   {k:12s} pooled '+'/'.join(f'{1-float((a[z]-q_[z]).square().sum()/a[z].square().sum()):.2f}' for z in a)+'  median window '+'/'.join(f'{float(v.median()):.2f}' for v in r),flush=True)
