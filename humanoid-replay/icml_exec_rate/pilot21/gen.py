"""round data: perturbed runs around edited commands; features now include the present edit of knots b-2..b+5. usage: gen.py out_prefix shard shards batches first_segment [policy.pt]
base command of a motion: random multiple (0..1.2) of two damped steps of the pooled response + small random edits; with a policy file, half of the motions use the closed-loop policy's own edits instead"""
import os,sys; sys.path[:0]=['/data/private/user8/opensource/icml_exec_rate/pilot20','/data/private/user8/opensource/icml_exec_rate/pilot21']
from jd import *
def feat(o,Q,U,mw,t0,q,v): # context + present edit (heading frame, spread units)
    c=ctx(o,Q,U,mw,t0,q,v); b=t0//KN; i=b[:,None]+torch.arange(-KP,KN_-KP,device=D); G=U.shape[1]; ok=((i>=0)&(i<G)).float()[:,:,None]; f=(U/SC_)[mw[:,None],i.clamp(0,G-1)]*ok; return torch.cat((c,rotxy(f[:,None],head(Q[mw,t0]))[:,0].flatten(1)),1)
if __name__=='__main__':
    os.chdir('/data/private/user8/opensource/icml_exec_rate/pilot21'); pre=sys.argv[1]; k,K,nb,fs=map(int,sys.argv[2:6]); pol=sys.argv[6] if len(sys.argv)>6 else None; O,_,zz=pool(); nn_=zz['n']; s0=np.cumsum(nn_)-nn_; q=zz['q']; O=O[::-1][fs:]; B=20; N=40; T=400; o=TTC(B*N); o1=TTC(B); o.g.manual_seed(3000+k+fs); AJ=torch.load('../pilot20/j0.pt')['A'].to(D); tt=time.time(); buf=[]; tot=0; G=T//KN+6; mid=torch.arange(B,device=D).repeat_interleave(N); am=torch.arange(B,device=D)
    if pol: import loop; PI=loop.Pol(pol)
    for b in range(k,nb*K,K):
        id=O[b*B:(b+1)*B]
        if len(id)<B: break
        Q=torch.tensor(np.stack([q[s0[i]+j*400:s0[i]+(j+1)*400] for i,j in id]).astype('f')).to(D); U=torch.zeros(B,G,35,device=D)
        for r in range(2): # two damped joint steps of the pooled response
            cmd,ref=o1.window(Q,am,torch.zeros_like(am),T+LA,U); _,_,X,_=runv(o1,cmd,ref,T-1); E0=[errs(o1,X,ref,cmd,head(Q[:,t]),t) for t in range(0,T-41,20)]+[torch.zeros(B,420,device=D)]; HH,gg=assemble(AJ,Q,torch.stack(E0,1),G); U=U-torch.linalg.solve(HH+1e-3*torch.eye(HH.shape[1],device=D),gg).view(B,G,35)*SC_
        U=U*(1.2*torch.rand(B,1,1,device=D,generator=o.g))
        if pol: V=loop.run(o1,Q,PI,copies=1,gain=0.)[0][:,:G]; U[:B//2]=V[:B//2]*(.5+.7*torch.rand(B//2,1,1,device=D,generator=o.g))
        U=U+.3*torch.rand(B,1,1,device=D,generator=o.g)*torch.randn(B,G,35,device=D,generator=o.g)*SC_
        sp=torch.exp(torch.rand(B,device=D,generator=o.g)*np.log(1/.3)+np.log(.3)); Z=sp[:,None,None,None]*torch.randn(B,N,G,35,device=D,generator=o.g); Z[:,0]=0.; V=U[:,None]+Z*SC_; cmd,ref=o.window(Q,mid,torch.zeros_like(mid),T+LA,V.flatten(0,1)); _,_,X,XV=runv(o,cmd,ref,T-1); fall=((X[:,:,2]-ref[:,1:T,2]).abs()>.25).view(B,N,-1)
        for t in range(10*((b//K)%2)+10,T-41,20):
            h=head(Q[:,t]); e=errs(o,X,ref,cmd,h.repeat_interleave(N,0),t).view(B,N,420); ok=~fall[:,:,:t+40].any(2).any(1)&(e.square().sum(2).max(1).values<.3)
            if not ok.any(): continue
            c=feat(o,Q,U,am,torch.full((B,),t,device=D),X.view(B,N,-1,36)[:,0,t-1],XV.view(B,N,-1,35)[:,0,t-1]); z=rotxy(feat8(Z,t//KN),h).flatten(2); buf.append((c[ok].cpu(),z[ok].half().cpu(),(e[ok]*30).half().cpu(),torch.full((int(ok.sum()),),b*100+(1 if pol else 0)))); tot+=int(ok.sum())
        if len(buf)>=340: torch.save([torch.cat([x[i] for x in buf]) for i in range(4)],f'd/{pre}{k}_{b:05d}.pt'); buf=[]; print(b,tot,f's {time.time()-tt:.0f}',flush=True)
    print('JOB_OK')
