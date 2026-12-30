"""replays of unedited training motions: what a predictor of the signed error can learn offline. Per piece of T steps and window: command context (first 924 columns of ctx, nothing of the replay), start-reset error [420], horizontal offset at the window start in the heading frame [2], fallen flag.
usage: gen_e.py outdir seed batches resp    env TRK, GB (pieces per batch), TP (steps per piece)"""
import sys; A=sys.argv; sys.argv=['x']; from core4 import *; sys.argv=A
src=open('/data/private/user8/opensource/icml_exec_rate/pilot31/gen3.py').read(); a,b=src.index("out,seed,nb="),src.index("FBK=int("); hd=src[a:b]; assert hd.count("N,T=int(os.environ.get('GB','128')),int(os.environ.get('NB','16')),400")==1
exec(hd.replace("N,T=int(os.environ.get('GB','128')),int(os.environ.get('NB','16')),400","N,T=int(os.environ.get('GB','2048')),16,int(os.environ.get('TP','600'))"))
E=None; clip=torch.arange(B,device=D); tot=0; t0_=time.time(); buf=[]
for b in range(nb):
    P=[piece() for _ in range(B)]; Q=torch.tensor(np.stack([p[0] for p in P])).to(D); Q[...,:2]-=Q[:,:1,:2].clone(); Q=ema(Q) if HG else Q
    if E is None: E=Ed(Q,resp)
    else: E.Q=Q; E.h=head(Q[:,20*torch.arange(E.W,device=D)])
    W,G=E.W,E.G; hh=E.h; U=torch.zeros(B,G,35,device=D); R=E.sims(clip,U,10**6*seed+b); X=[]; Y=[]; O=[]; BW=[]
    for i in clip.split(256):
        k=len(i); e,o,c=E.lin(R,i[:,None].expand(-1,W),1,hh[i]); x=ctx(E.fk,Q[i],U[i],torch.arange(k,device=D).repeat_interleave(W),(torch.arange(W,device=D)*20).repeat(k),c['q'].flatten(0,1),c['v'].flatten(0,1))[:,:924].view(k,W,924); X.append(x.half().cpu()); Y.append(e[:,0].half().cpu()); O.append(torch.einsum('cwab,cwb->cwa',E.L.heads(hh[i]),o[:,0]).half().cpu()); BW.append(c['bw'][:,0].half().cpu())
    fid=torch.tensor([p[1]*10**6+p[2] for p in P]); buf.append((torch.cat(X),torch.cat(Y),torch.cat(O),torch.cat(BW),fid)); tot+=B*W; print(b,tot,f's {time.time()-t0_:.0f} glob {float(R["glob"].log().mean().exp()):.1f} falls {100*float(R["bad"].mean()):.0f}% offset cm {100*float(O[-1].float().norm(dim=-1).mean()):.1f}',flush=True)
torch.save([torch.cat([x[i] for x in buf]) for i in range(5)],f'{out}/{seed}.pt'); print('JOB_OK')
