"""joint Gauss-Newton step for the whole motion. The response of a window's error to ALL nearby knots (also those before its start, acting through the state) is learned on training motions,
so the steps of all windows are solved together. 
fit: jt.py fit out batches [spread]      run: jt.py run first m T out steps arm ...   arm = lam1,lam2,...[:r]  (damping ladder in 1e-4 m^2; best copy per motion is kept; r refresh passes)"""
import os; from gn import *; from sh2 import sub
KB,KF=6,6 # knots b-6 .. b+5
def feats(Z,b): """Z [...,G,35] in units of SC_, window start knot b -> [...,12,35] zero-padded"""; G=Z.shape[-2]; i=torch.arange(b-KB,b+KF,device=D); v=((i>=0)&(i<G)).float()[:,None]; return Z[...,i.clamp(0,G-1),:]*v
def fitmain(out,nb,sp):
    O,_,zz=pool(); n=zz['n']; s0=np.cumsum(n)-n; q=zz['q']; O=O[::-1]; B=20; N=40; T=400; o=TTC(B*N); o.g.manual_seed(99); t0=time.time(); d=12*35; Sxx=torch.zeros(d,d,device=D,dtype=torch.double); Sxe=torch.zeros(d,420,device=D,dtype=torch.double); G=T//KN+6; mid=torch.arange(B,device=D).repeat_interleave(N); si=torch.tensor(SUB,device=D); tot=0
    for b in range(nb):
        id=O[2000+b*B:2000+(b+1)*B]; Q=torch.tensor(np.stack([q[s0[i]+j*400:s0[i]+(j+1)*400] for i,j in id]).astype('f')).to(D); Z=sp*torch.randn(B,N,G,35,device=D,generator=o.g); hk=head(Q[:,(torch.arange(G,device=D)*KN).clamp(max=T-1)].reshape(-1,36)).view(B,G,2); U=Z*SC_ # world frame units; xy spread is isotropic
        cmd,ref=o.window(Q,mid,torch.zeros_like(mid),T+LA,U.flatten(0,1)); _,_,X=o.run(cmd,ref,T-1); fall=((X[:,:,2]-ref[:,1:T,2]).abs()>.25).view(B,N,-1); A=None
        if b==nb-1: A=torch.linalg.solve(Sxx+1e-3*Sxx.diagonal().mean()*torch.eye(d,device=D),Sxe); num=den=0
        for t in range(0,T-41,20):
            ok=~fall[:,:,:t+40].any(2); a=X[:,t+si].reshape(-1,36); r=ref[:,t+si+1].reshape(-1,36); e=(o.pts(a)-o.pts(r)).view(B,N,10,14,3)
            if t: dx=(X[:,t-1,:2]-cmd[:,t,:2]).view(B,N,1,1,2); e=torch.cat((e[...,:2]-dx,e[...,2:]),-1) # position error reset at the window start
            h=head(Q[:,t]); hx,hy=h[:,0].view(-1,1,1,1),h[:,1].view(-1,1,1,1); e=torch.stack((hx*e[...,0]+hy*e[...,1],-hy*e[...,0]+hx*e[...,1],e[...,2]),-1).clamp(-1,1).view(B,N,420)*WV.sqrt(); z=rotxy(feats(Z,t//KN),h).view(B,N,d); wt=ok.float()[:,:,None]; c=wt.sum(1,keepdim=True).clamp(min=1); z=((z-(z*wt).sum(1,keepdim=True)/c)*wt).double(); e=((e-(e*wt).sum(1,keepdim=True)/c)*wt).double()
            if A is not None: num+=float((e-z@A).square().sum()); den+=float(e.square().sum())
            Sxx+=torch.einsum('wna,wnb->ab',z,z); Sxe+=torch.einsum('wna,wnb->ab',z,e); tot+=int(ok.sum())
        if A is not None: print('held-out share of error-vector variance explained by the joint response',round(1-num/den,3))
        if b%5==4: print(b+1,tot,f'fallen {float(fall.any(2).float().mean()):.2f} s {time.time()-t0:.0f}',flush=True)
    A=torch.linalg.solve(Sxx+1e-3*Sxx.diagonal().mean()*torch.eye(d,device=D),Sxe); torch.save(dict(A=A.float().cpu(),n=tot),out); print('response energy by knot from b-6',' '.join(f'{x*1e4:.2f}' for x in A.view(12,35,420).square().sum((1,2)).tolist())); print('JOB_OK')
def runv(o,cmd,ref,H):
    """as TTC.run from the reference start, also returns velocities"""
    e=o.e; n=o.n; ids=torch.arange(n,device=D); e.M=Mot(cmd,o.fk,D); e.reset(ids,torch.zeros(n,dtype=torch.long,device=D),ids); e.qp[:]=ref[:,0]; e.qv[:]=torch.cat(((ref[:,1,:3]-ref[:,0,:3])*50,torch.zeros(n,3,device=D),(ref[:,1,7:]-ref[:,0,7:])*50),1); e.wsa[:]=0.; e.last[:]=0.; e.net.reset(e.C,ids); X=torch.empty(n,H,36,device=D); V=torch.empty(n,H,35,device=D)
    with torch.no_grad():
        for t in range(H): e.sense(); a=e.net(e.base(),e.C); e.physics(a); e.t+=1; X[:,t]=torch.nan_to_num(e.qp,nan=9.,posinf=9.,neginf=-9.); V[:,t]=torch.nan_to_num(e.qv).clamp(-50,50)
    return None,None,X,V
def assemble(A,Q,E,G):
    """normal equations over all knots. E [m,W,420] weighted errors, heading frame of each window"""
    m,W=E.shape[:2]; HH=torch.zeros(m,(G+12)*35,(G+12)*35,device=D); gg=torch.zeros(m,(G+12)*35,device=D); AA=A@A.T
    for j in range(W):
        h=head(Q[:,20*j]); b=2*j; Rm=torch.eye(35,device=D).expand(m,35,35).clone(); Rm[:,0,0]=h[:,0]; Rm[:,0,1]=h[:,1]; Rm[:,1,0]=-h[:,1]; Rm[:,1,1]=h[:,0]; R=torch.zeros(m,420,420,device=D)
        for k in range(12): R[:,k*35:k*35+35,k*35:k*35+35]=Rm
        s=slice((b-KB+6)*35,(b+KF+6)*35); HH[:,s,s]+=R.transpose(1,2)@AA@R; gg[:,s]+=(R.transpose(1,2)@(A@E[:,j].T).T[:,:,None])[:,:,0]
    s=slice(6*35,(6+G)*35); return HH[:,s,s],gg[:,s]
def srch5(os_,Q,p,lams,A,REF=4,warm=6):
    m,T,_=Q.shape; L=len(lams); w1=Win(os_[0],Q,1); wL=Win(os_[1],Q.repeat_interleave(L,0),1); G=w1.G; U=torch.zeros(m,G,35,device=D); z1=torch.zeros(m*w1.W,1,w1.k,35,device=D); zL=torch.zeros(m*L*w1.W,1,w1.k,35,device=D); C=[]; ch=[]
    def go(w,U,z,S,k):
        w.S=S
        for i in range(k): c,E=runx(w,U,z)
        return w.S,c[:,0],E[:,0]*WV.sqrt()
    S,c,E=go(w1,U,z1,None,warm); C.append(c.mean(-1).view(m,-1)); cur=score_cost(c).view(m,-1); W=w1.W; am=torch.arange(m,device=D)
    for it in range(p):
        HH,gg=assemble(A,Q,E.view(m,W,420),G); I=torch.eye(HH.shape[1],device=D); X=torch.stack([-torch.linalg.solve(HH+l*I,gg) for l in lams],1).view(m,L,G,35); V=(U[:,None]+X*SC_).flatten(0,1); ix=(torch.arange(m*W,device=D).view(m,1,W).expand(-1,L,-1)).reshape(-1); SL,cL,EL=go(wL,V,zL,sub(S,ix),REF); y=score_cost(cL).view(m,L,W); tot=torch.cat((cur.sum(1)[:,None],y.sum(2)),1); j=tot.argmin(1); ch.append(j.cpu()); u=j>0; jj=(j-1).clamp(min=0); pick=(am[:,None]*L*W+jj[:,None]*W+torch.arange(W,device=D)).reshape(-1); uw=u.repeat_interleave(W)
        U=torch.where(u[:,None,None],V.view(m,L,G,35)[am,jj],U); f=lambda a,b:torch.where(uw.view(-1,*[1]*(a.dim()-1)),b[pick],a); S={k:(f(S[k],SL[k]) if k!='C' else {a:f(S['C'][a],SL['C'][a]) for a in S['C']}) for k in S}; E=f(E,EL); c=f(c,cL); cur=score_cost(c).view(m,-1); C.append(c.mean(-1).view(m,-1))
    return torch.stack(C),U,torch.stack(ch)
if __name__=='__main__':
    if sys.argv[1]=='fit': fitmain(sys.argv[2],int(sys.argv[3]),float(sys.argv[4]) if len(sys.argv)>4 else .5); sys.exit()
    first,m,T=map(int,sys.argv[2:5]); out=sys.argv[5]; p=int(sys.argv[6]); Q=fresh(first,m,T); W=len(range(0,T-1,20)); A=torch.load(os.environ.get('JR','j0.pt'))['A'].to(D); res={}; t0=time.time(); k=min(m,4)
    for a in sys.argv[7:]:
        x=a.split(':'); lams=[float(v)*1e-4 for v in x[0].split(',')]; oo=(TTC(k*W),TTC(k*W*len(lams))); C=[]; Us=[]; I=[]
        for s in range(0,m,k): y=Q[s:s+k]; n=len(y); y=torch.cat((y,y[:1].expand(k-n,-1,-1))); c,u,i=srch5(oo,y,p,lams,A,REF=int(x[1]) if len(x)>1 else 4); C.append(c[:,:n].cpu()); Us.append(u[:n].cpu()); I.append(i[:,:n])
        del oo; torch.cuda.empty_cache(); C=torch.cat(C,1); I=torch.cat(I,1); res[a]=dict(C=C,U=torch.cat(Us)); torch.save(res,out+'.pt'); print(f'{a:24s} rms '+' '.join(f'{x:.2f}' for x in (C.mean((1,2)).sqrt()*100).tolist())+' | median window '+' '.join(f'{x:.2f}' for x in (C.flatten(1).median(1).values.sqrt()*100).tolist())+' | choices '+' '.join(''.join(map(str,r)) for r in I.tolist())+f'  s {time.time()-t0:.0f}',flush=True)
    print('JOB_OK')
