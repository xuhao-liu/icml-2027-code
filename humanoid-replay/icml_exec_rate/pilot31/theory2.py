"""the numbers of the theorem for the learned response of real motions: R_0, R_r/R_0 and the replays that a ranked search needs at least.
usage: theory.py first m T resp lam[,lam..]"""
import sys; A=sys.argv; sys.argv=['x']; from edit import *; import wr; sys.argv=A
first,m,T=map(int,A[1:4]); Q=other(os.environ['SRC'],first,m,T); Q=ema(Q) if HG else Q; TT=int(os.environ.get('TT','0')); Q=Q[:,:TT] if TT else Q; print('length',Q.shape[1]); E=Editor(Q,A[4]); W,G=E.W,E.G; clip=torch.arange(m,device=D); O={}
with torch.no_grad():
    R=E.sims(clip,torch.zeros(m,G,35,device=D),5); e,o,c=E.lin(R,clip[:,None].expand(-1,W),1,E.h); c=dict(c); c['bw']=c['bw'].mean(1); e,o=e.mean(1),o.mean(1)
    for i in range(m):
        ix=clip[i:i+1]; A_=E.response({k:v[ix] for k,v in c.items()},ix)[0]; J,Of=wr.jac(A_,E.h[i],c['sat'][i],G,E.g); h=E.h[i]; Rh=torch.stack((torch.stack((h[:,0],h[:,1]),-1),torch.stack((-h[:,1],h[:,0]),-1)),1)
        P=torch.zeros(10,14,3,2,device=D); P[:,:,0,0]=SQ[...,0]; P[:,:,1,1]=SQ[...,1]; PO=torch.einsum('ia,wab->wib',P.view(420,2),Rh); Jg=(J+PO@Of).double(); eg=(e[i]+(PO@o[i][:,:,None])[:,:,0]).double(); n=G*35
        for wt in (0,1):
            s_=(1/((eg.view(W,140,3)/SQ.view(1,140,3).double()).norm(dim=-1)+.02)).clamp(max=50).sqrt()[...,None].expand(-1,-1,3).reshape(W,420,1) if wt else 1.; Jw=Jg*s_*(.1**.5 if wt else 1.); ew=eg*(s_[:,:,0]*.1**.5 if wt else 1.); H0=torch.einsum('wia,wib->ab',Jw,Jw); gr=(Jw*ew[:,:,None]).sum((0,1))
            for lam in [float(x) for x in A[5].split(',')]:
                H=H0+lam*torch.eye(n,device=D,dtype=torch.float64); L_=torch.linalg.cholesky(H); B=torch.linalg.solve_triangular(L_,Jw.flatten(0,1).T,upper=False).T.view(W,420,n); ev,Uv=torch.linalg.eigh((B@B.transpose(1,2)).cpu()); S=ev.flip(1).clamp(min=0); R0=float(S.sum()); tail=[float(S[:,r:].sum())/R0 for r in (1,2,4,8,16)]
                # the same shares for the measured error: reducible part left when r leading left singular vectors of every error are kept
                u=torch.linalg.solve_triangular(L_,-gr[:,None],upper=False)[:,0]; Us=Uv.flip(2).to(D); lf=[]
                for r in (1,2,4,8,16):
                    er=(Us[:,:,:r]@(Us[:,:,:r].transpose(1,2)@ew[:,:,None]))[:,:,0]; ur=-torch.einsum('wia,wi->a',B,er); lf.append(float((ur-u).square().sum()/u.square().sum()))
                O.setdefault((wt,lam),[]).append([R0,float(n),*tail,*lf,float(S[:,0].sum()/R0)])
    for k,v in O.items():
        v=np.array(v); q=np.median(v,0); print('weights 1/|e|' if k[0] else 'plain       ','lam',k[1],'n',int(q[1]),'R0',round(q[0]),'R_r/R0 r=1,2,4,8,16',np.round(q[2:7],3).tolist(),'measured errors: share left',np.round(q[7:12],4).tolist(),'| ranked: replays for half',round(q[0]/2),'for a tenth left',round(q[0]/2*math.log2(10)),flush=True)
print('JOB_OK')