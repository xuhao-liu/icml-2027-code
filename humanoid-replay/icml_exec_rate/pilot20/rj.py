"""joint Gauss-Newton search with a context-dependent response. usage: rj.py first m T out passes arm ...
arm = resp|lam1,lam2,..[|refresh[|block]]    resp: network rj*.pt or pooled j*.pt; damping ladder in 1e-4 m^2; copies are compared per block of `block` windows (0 = whole motion), then optional |upd|keep: Bayes update of each window's response by the error trajectories of the trial steps, noise upd (spread units^2); then |P|sp: P random probes per pass of spread sp (resp 'zero' = no offline knowledge); then |wg: weight of the accumulated horizontal offset, changes are blended over the block borders by the next step
reported: rms window cost, settled start states (8 refreshes), after every update"""
import os; from jd import *; from rj_net import loadnet; from sh2 import sub
FAST=int(os.environ.get('FAST','0'))
class JR:
    def __init__(s,f): s.net=loadnet(f) if 'rj' in os.path.basename(f) else None; s.A=None if s.net else torch.zeros(280,420,device=D) if f=='zero' else torch.load(f)['A'].to(D)[4*35:]
    @torch.no_grad()
    def __call__(s,c): return s.net(c)/30 if s.net else s.A.expand(len(c),-1,-1)
def asm(A,E,h,W,G):
    """A [m*W,280,420] heading-frame responses to knots b-2..b+5, E [m*W,420] -> H, g over the G knots, world frame"""
    n=len(A); m=n//W; B=A.view(n,8,35,420).clone(); hx,hy=h[:,0].view(-1,1,1),h[:,1].view(-1,1,1); a0,a1=B[:,:,0].clone(),B[:,:,1].clone(); B[:,:,0]=hx*a0-hy*a1; B[:,:,1]=hy*a0+hx*a1; B=B.flatten(1,2); HH=torch.zeros(m,(G+10)*35,(G+10)*35,device=D); gg=torch.zeros(m,(G+10)*35,device=D); M=(B@B.transpose(1,2)).view(m,W,280,280); v=(B@E[:,:,None])[:,:,0].view(m,W,280)
    for j in range(W): s=slice((2*j-KP+2)*35,(2*j-KP+2+KN_)*35); HH[:,s,s]+=M[:,j]; gg[:,s]+=v[:,j]
    s=slice(70,70+G*35); return HH[:,s,s],gg[:,s]
def drift(A,h,W,G,U,S,Q,wg):
    """rows of the accumulated horizontal offset at the start of windows 1..W-1. returns its normal equations and its present value [m,W-1,2]. S: states 20 frames after each window start (pelvis), U knots"""
    n=len(A); m=n//W; T=Q.shape[1]; iw=[(4*14+p)*3 for p in range(14)]; sq=WV.sqrt()[4*42]; a=torch.stack([sum(A[:,:,i+c] for i in iw)/14/sq for c in (0,1)],2).view(n,8,35,2).clone(); hx,hy=h[:,0].view(-1,1,1),h[:,1].view(-1,1,1); a0,a1=a[:,:,0].clone(),a[:,:,1].clone(); a[:,:,0]=hx*a0-hy*a1; a[:,:,1]=hy*a0+hx*a1; b0,b1=a[...,0].clone(),a[...,1].clone(); h2x,h2y=h[:,0].view(-1,1,1),h[:,1].view(-1,1,1); a=torch.stack((h2x*b0-h2y*b1,h2y*b0+h2x*b1),-1) # output back to world axes as well
    R=torch.zeros(m,W,(G+10)*35,2,device=D); a=a.view(m,W,280,2); st=torch.arange(W,device=D)*20
    for j in range(W): R[:,j,(2*j-KP+2)*35:(2*j-KP+2+KN_)*35]+=a[:,j]
    R=R[:,:,70:70+G*35]; sc=SC_[0]
    for j in range(W): R[:,j,2*j*35,0]-=sc; R[:,j,2*j*35+1,1]-=sc
    end=(st+20).clamp(max=T-1); d=S['qp'][:,:2].view(m,W,2)-Q[:,end,:2]; r=d-U[:,2*torch.arange(W,device=D),:2]; P=U[:,:1,:2]+r.cumsum(1); RP=R.cumsum(1); RP[:,:,0,0]+=sc; RP[:,:,1,1]+=sc; RP,P=RP[:,:-1],P[:,:-1]; X=RP.permute(0,2,1,3).flatten(2)*wg**.5; p=P.flatten(1)*wg**.5; return X@X.transpose(1,2),(X@p[:,:,None])[:,:,0],P
def solve(HH,gg,l):
    A=HH.clone(); A.diagonal(dim1=1,dim2=2).add_(l); return -torch.cholesky_solve(gg[:,:,None],torch.linalg.cholesky(A))[:,:,0]
def srch7(os_,Q,p,rp,lams,REF=4,block=0,warm=6,ev=True,upd=0.,keep=1.,P=0,sp=.5,seed=0,wg=0.):
    m,T,_=Q.shape; L=len(lams); w1=Win(os_[0],Q,1); wL=Win(os_[1],Q.repeat_interleave(L,0),1); G=w1.G; W=w1.W; U=torch.zeros(m,G,35,device=D); z1=torch.zeros(m*W,1,w1.k,35,device=D); zL=torch.zeros(m*L*W,1,w1.k,35,device=D); wP=Win(os_[2],Q.repeat_interleave(P,0),1) if P else None; zP=torch.zeros(m*max(P,1)*W,1,w1.k,35,device=D); gen=torch.Generator(device=D).manual_seed(seed+17); C=[]; ch=[]; dr=[]; n=m*W; ar=torch.arange(n,device=D); lf=torch.where(w1.t0==0,ar,ar-1)
    def go(w,U,z,S,k):
        w.S=None if S is None else dict(S) # runs replace entries of the dict they are given
        for i in range(k):
            if i<k-1 and FAST: w.H=20; w.run(U,z); w.H=40; continue # refreshes need only the 20 steps that hand over the state
            S0=w.S; c,E=runx(w,U,z)
        return w.S,c[:,0],E[:,0]*WV.sqrt(),S0
    S,c,E,S0=go(w1,U,z1,None,warm); am=torch.arange(m,device=D); dA=torch.zeros(n,280,420,device=D)
    def loc8(X): # [m,L,G,35] edits in spread units -> [n,L,280] heading frame, knots b-2..b+5 of every window
        r=torch.stack([feat8(X,2*j) for j in range(W)],1).flatten(0,1); return rotxy(r,w1.h).flatten(2)
    for it in range(p+1):
        if ev: _,c8,_,_=go(w1,U,z1,S,8); C.append(c8.mean(-1).view(m,-1).cpu())
        if it==p: break
        q,v=S0['qp'][lf].clone(),S0['qv'][lf].clone(); f=w1.t0==0; q[f]=Q[:,0]; v[f]=0.; 
        A=rp(ctx(os_[0],Q,U,w1.mw,w1.t0,q,v))+dA
        if P: # random probes of the whole command, response = prior + Bayes (ridge) fit of the probes
            Xp=sp*torch.randn(m,P,G,35,device=D,generator=gen); Xp[...,:2]*=1.; ixp=ar.view(m,1,W).expand(-1,P,-1).reshape(-1); _,cP,EP,_=go(wP,(U[:,None]+Xp*SC_).flatten(0,1),zP,sub(S,ixp),REF); xp=loc8(Xp); de=EP.view(m,P,W,420).transpose(1,2).reshape(n,P,420)-E[:,None]; good=(score_cost(cP).view(m,P,W).transpose(1,2).reshape(n,P)<.3).float()[:,:,None]; xp=xp*good; de=de*good; Rr=de-xp@A; A=A+xp.transpose(1,2)@torch.linalg.solve(xp@xp.transpose(1,2)+upd*torch.eye(P,device=D),Rr)
        HH,gg=asm(A,E,w1.h,W,G)
        if wg: H2,g2,Pn=drift(A,w1.h,W,G,U,S,Q,wg); HH=HH+H2; gg=gg+g2; dr.append(float(Pn.norm(dim=2).mean())*100)
        X=torch.stack([solve(HH,gg,l) for l in lams],1).view(m,L,G,35); V=(U[:,None]+X*SC_).flatten(0,1); ix=ar.view(m,1,W).expand(-1,L,-1).reshape(-1); SL,cL,EL,S0L=go(wL,V,zL,sub(S,ix),REF); y=score_cost(cL).view(m,L,W)
        if upd and not P:
            xl=loc8(X); de=EL.view(m,L,W,420).transpose(1,2).reshape(n,L,420)-E[:,None]; R=de-xl@A; K=xl@xl.transpose(1,2)+(upd+.05*xl.square().sum(2).mean(1))[:,None,None]*torch.eye(L,device=D) if False else xl@xl.transpose(1,2)+torch.diag_embed(upd+.1*xl.square().sum(2)); dA=keep*(dA+xl.transpose(1,2)@torch.linalg.solve(K,R))
        cur=score_cost(c).view(m,1,W); tot=torch.cat((cur,y),1)
        if block: nb=(W+block-1)//block; pad=nb*block-W; j=torch.nn.functional.pad(tot,(0,pad)).view(m,L+1,nb,block).sum(3).argmin(1).repeat_interleave(block,1)[:,:W]
        else: j=tot.sum(2).argmin(1)[:,None].expand(m,W)
        ch.append(torch.stack([(j==i).float().mean() for i in range(L+1)]).cpu()); allV=torch.cat((U[:,None],V.view(m,L,G,35)),1); kj=torch.cat((j[:,:1],j.repeat_interleave(2,1)),1); kj=torch.cat((kj,kj[:,-1:].expand(m,max(0,G-kj.shape[1]))),1)[:,:G]; U=allV[am[:,None],kj,torch.arange(G,device=D)]
        jj=(j-1).clamp(min=0).reshape(-1); pick=w1.mw*L*W+jj*W+(ar%W); u=(j>0).reshape(-1); fx=lambda a,b:torch.where(u.view(-1,*[1]*(a.dim()-1)),b[pick],a); mix=lambda P,R:{k:(fx(P[k],R[k]) if k!='C' else {a:fx(P['C'][a],R['C'][a]) for a in P['C']}) for k in P}; S=mix(S,SL)
        if block: S,c,E,S0=go(w1,U,z1,S,REF)
        else: S0=mix(S0,S0L); E=fx(E,EL); c=fx(c,cL)
    if wg: print('   accumulated offset by pass, cm',' '.join(f'{x:.1f}' for x in dr),flush=True)
    return (torch.stack(C) if ev else None),U,torch.stack(ch)
if __name__=='__main__':
    first,m,T=map(int,sys.argv[1:4]); out=sys.argv[4]; p=int(sys.argv[5]); Q=fresh(first,m,T); W=len(range(0,T-1,20)); res={}; t0=time.time(); k=min(m,int(os.environ.get('MB',4)))
    for a in sys.argv[6:]:
        x=a.split('|'); rp=JR(x[0]); lams=[float(v)*1e-4 for v in x[1].split(',')]; P_=int(x[6]) if len(x)>6 else 0; oo=(TTC(k*W),TTC(k*W*len(lams)),TTC(k*W*P_) if P_ else None); C=[]; Us=[]; I=[]
        for s in range(0,m,k): y=Q[s:s+k]; n=len(y); y=torch.cat((y,y[:1].expand(k-n,-1,-1))); c,u,i=srch7(oo,y,p,rp,lams,REF=int(x[2]) if len(x)>2 else 4,block=int(x[3]) if len(x)>3 else 0,upd=float(x[4]) if len(x)>4 else 0.,keep=float(x[5]) if len(x)>5 else 1.,P=P_,sp=float(x[7]) if len(x)>7 else .5,seed=s,wg=float(x[8]) if len(x)>8 else 0.); C.append(c[:,:n].cpu()); Us.append(u[:n].cpu()); I.append(i)
        del oo; torch.cuda.empty_cache(); C=torch.cat(C,1); I=torch.stack(I).mean(0); res[a]=dict(C=C,U=torch.cat(Us)); torch.save(res,out+'.pt'); print(f'{a:36s} rms '+' '.join(f'{x:.2f}' for x in (C.mean((1,2)).sqrt()*100).tolist())+' | median window '+' '.join(f'{x:.2f}' for x in (C.flatten(1).median(1).values.sqrt()*100).tolist())+' | kept share by pass '+' '.join('/'.join(f'{100*v:.0f}' for v in r) for r in I.tolist()[:4])+f'  s {time.time()-t0:.0f}',flush=True)
    print('JOB_OK')
