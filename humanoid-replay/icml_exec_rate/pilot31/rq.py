"""quality of the learned response where the editor uses it: random probes of single windows started from the states of a whole replay under a given command.
usage: rq.py first m resp command.pt|0 probes windows      explained variance of the centred error vectors, split into pelvis displacement after 0.4 s and shape (points relative to the pelvis)"""
import sys; A=sys.argv; sys.argv=['x']; from core import *; sys.argv=A
first,m=int(A[1]),int(A[2]); resp=A[3]; NP=int(A[5]); NW=int(A[6]); Q=other(os.environ['SRC'],first,m,1500); Q=ema(Q) if HG else Q; m=len(Q); E=Ed(Q,resp); U0=torch.zeros(m,E.G,35,device=D) if A[4]=='0' else torch.load(A[4])['U'].to(D)[:m,:E.G]
@torch.no_grad()
def states(o,Q,U,g,gy,seed=11):
    """whole replay that keeps the complete simulator and controller state at every window start"""
    m,T,_=Q.shape; mid=torch.arange(m,device=D); o.g.manual_seed(seed); G=U.shape[1]; U=torch.cat((U,torch.zeros(m,6,35,device=D)),1).clone(); off=torch.zeros(m,G+8,2,device=D); offy=torch.zeros(m,G+8,device=D); z=torch.zeros(m,dtype=torch.long,device=D); S=None; O=[]; bad=torch.zeros(m,dtype=torch.bool,device=D); B=[]
    for t0 in range(0,T-1,KN):
        b=t0//KN; cmd,ref=o.window(Q,mid,z+t0,KN+LA,U[:,b:b+3]); _,S,X=o.run(cmd,ref,KN,S,None if S is None else mid,None if S is None else z.bool(),keep=KN,noise=1e-3 if S is None else 0.); k=b+1
        bad|=((X[:,:,2]-ref[:,1:KN+1,2]).abs()>.25).any(1)
        if gy: dy=yaw(X[:,-1,3:7])-yaw(ref[:,KN,3:7]); dy=torch.atan2(dy.sin(),dy.cos()); sy=(-gy*(dy+offy[:,k+1]-offy[:,k])).clamp(-.15,.15); U[:,k+2:,5]+=sy[:,None]; offy[:,k+2:]+=sy[:,None]
        d=X[:,-1,:2]-ref[:,KN,:2]; s=(-g*(d+off[:,k+1]-off[:,k])).clamp(-.15,.15); U[:,k+2:,:2]+=s[:,None]; off[:,k+2:]+=s[:,None]
        if (b+1)%2==0 and t0+KN+45<T: O.append(S); B.append(bad.clone())
    return O,U[:,:G+6],torch.stack(B,1)
O,Ux,B=states(TTC(m),Q,U0,E.g,E.gy); rng=np.random.default_rng(3); al=[(c,j) for c in range(m) for j in range(len(O)) if not bool(B[c,j])]; pk=[al[i] for i in rng.permutation(len(al))[:NW]]; c_=torch.tensor([p[0] for p in pk],device=D); j_=torch.tensor([p[1] for p in pk],device=D); nw=len(pk)   # window j_+1 starts at the state j_
cat=lambda f:torch.stack([f(O[j])[c] for c,j in pk]); S=dict(qp=cat(lambda s:s['qp']),qv=cat(lambda s:s['qv']),wsa=cat(lambda s:s['wsa']),last=cat(lambda s:s['last']),C={k:cat(lambda s:s['C'][k]) for k in O[0]['C']}); w=j_+1; b=2*w; t0=20*w
h=E.h[c_,w]; q0=S['qp'].clone(); v0=torch.nan_to_num(S['qv']).clamp(-50,50); o1=TTC(1); A_=E.rp(ctx(o1,Q,Ux,c_,t0,q0,v0)).view(nw,280,420).clone(); Am=A_.mean(0,keepdim=True); on=TTC(nw*NP); ii=torch.arange(nw,device=D).repeat_interleave(NP)
kn=(b[:,None]+torch.arange(6,device=D)); Uw=Ux[c_[:,None],kn.clamp(max=Ux.shape[1]-1)]; Rh=E.L.heads(h)
def run(X):
    """X [nw,NP,6,35] units, world axes -> error vectors [nw,NP,420] heading axes"""
    V=Uw[:,None]+X*SC_; cmd,ref=on.window(Q,c_[ii],t0[ii],40+LA,V.flatten(0,1)); _,_,Y=on.run(cmd,ref,40,S,ii,torch.zeros(len(ii),dtype=torch.bool,device=D)); f=slice(3,40,4); y=Y[:,f]; r=ref[:,1:41][:,f]; e=on.pts(y.reshape(-1,36))-on.pts(r.reshape(-1,36)); e=e.view(nw,NP,10,14,3).clone(); e[...,:2]-=(S['qp'][:,:2]-ref.view(nw,NP,-1,36)[:,0,0,:2])[:,None,None,None]; hx,hy=h[:,0].view(-1,1,1,1),h[:,1].view(-1,1,1,1); return (torch.stack((hx*e[...,0]+hy*e[...,1],-hy*e[...,0]+hx*e[...,1],e[...,2]),-1)*SQ).flatten(2),(Y[...,2]-ref[:,1:41,2]).abs().amax(1).view(nw,NP)>.25
def parts(d): x=(d.view(*d.shape[:-1],10,14,3)/SQ); p=x[...,4,:,:2].mean(-2); s=x.clone(); s[...,:2]-=x[...,:2].mean(-2,keepdim=True); return dict(all=d,pelvis=p,shape=(s*SQ).flatten(-3))
gen=torch.Generator(device=D).manual_seed(0)
for sg in (.1,.3,1.):
    for grp in ('all','xy','joints'):
        X=sg*torch.randn(nw,NP,6,35,device=D,generator=gen)
        if grp=='xy': X[...,2:]=0
        if grp=='joints': X[...,:6]=0
        e,bad=run(X); f=torch.zeros(nw,NP,8,35,device=D); f[:,:,2:]=X; f=f.clone(); f[:,:,2:,:,]=X; f[...,:2]=f[...,:2]-f[:,:,2:3,:2]; f[:,:,:2,:2]=0; f[...,:2]=torch.einsum('nab,npkb->npka',Rh,f[...,:2].clone()); f=f.flatten(2); ok=(~bad).float()[...,None]; ctr=lambda x:(x-(x*ok).sum(1,keepdim=True)/ok.sum(1,keepdim=True).clamp(min=1))*ok
        de=ctr(e); P={'net':ctr(f@A_),'mean of the net':ctr(f@Am)}; tr,te=slice(0,NP*3//4),slice(NP*3//4,NP)
        for up in (3.,30.,300.):
            F=ctr(f)[:,tr]/sg; K=F@F.transpose(1,2)+up*torch.eye(F.shape[1],device=D); P[f'net + {F.shape[1]} probes, {up:g}']=P['net']+ctr(f)/sg@(F.transpose(1,2)@torch.linalg.solve(K,(de-P['net'])[:,tr]))
        out=[]
        for k,p in P.items(): a,q_=parts(de[:,te]),parts(p[:,te]); out.append(f'{k}: '+'/'.join(f'{1-float((a[z]-q_[z]).square().sum()/a[z].square().sum()):.2f}' for z in a)+' med '+'/'.join(f'{float((1-(a[z]-q_[z]).square().sum((1,2))/a[z].square().sum((1,2)).clamp(min=1e-12)).median()):.2f}' for z in a))
        print(f'probe {sg:g} {grp:6s} falls {100*float(bad.float().mean()):.1f}%  rms effect pelvis {100*float(parts(de)["pelvis"].square().sum(-1).mean().sqrt()):.1f} cm  [all/pelvis/shape] '+' | '.join(out),flush=True)
# structure of the horizontal response: x command (heading) -> x of the pelvis relative to the desired motion, frames 4..40 (rows) x knots b-2..b+5 (columns), cm per 10 cm
def show(A,nm): B=(A.view(8,35,10,14,3)[:,0,:,:,0]/SQ[...,0]).mean(-1).T/sc*10; print(nm); [print('   ',' '.join(f'{float(v):6.2f}' for v in r)) for r in B]
X=.3*torch.randn(nw,NP,6,35,device=D,generator=gen); e,bad=run(X); f=torch.zeros(nw,NP,8,35,device=D); f[:,:,2:]=X; f[...,:2]=f[...,:2]-f[:,:,2:3,:2]; f[:,:,:2,:2]=0; f[...,:2]=torch.einsum('nab,npkb->npka',Rh,f[...,:2].clone()); f=f.flatten(2); ok=(~bad).float()[...,None]; de=ctr(e); f=ctr(f); tr=torch.arange(nw,device=D)<nw*3//4
F=f[tr].flatten(0,1); Y=de[tr].flatten(0,1); 
for rd in (1.,10.,100.): Aw=torch.linalg.solve(F.T@F+rd*torch.eye(280,device=D),F.T@Y); q_=parts(f[~tr]@Aw); a=parts(de[~tr]); n_=parts((f@A_)[~tr]); print(f'constant matrix from {int(tr.sum())} windows x {NP} probes, ridge {rd:g}, on other windows [all/pelvis/shape]: '+'/'.join(f'{1-float((a[z]-q_[z]).square().sum()/a[z].square().sum()):.2f}' for z in a),'net there: '+'/'.join(f'{1-float((a[z]-n_[z]).square().sum()/a[z].square().sum()):.2f}' for z in a),flush=True)
show(Am[0],'mean of the net'); show(Aw,'fitted on windows')
