"""what a learner may read from a whole replay, everything else equal: same response, same joint solve, same dampings, same choice of the step.
Observation of window j: y_j=(start-reset, global error vector), 840 numbers. Learners per round:
 vec        the signed vectors of one replay
 J<r>       r signed projections of y_j on the directions of the error that the solve can change most (leading left singular vectors of the damped response of the window)
 E<r>,R<r>  same with principal directions of the errors of other motions / random directions;  off: the horizontal offset at the window start only
 s<q>       window scores |y_j|^2 of the same replay and of q further replays with known random edits (covariance sg^2 (H+damping)^-1): linear regression for y_j
 S<q>       as s, but one score per replay for the whole motion
 b<N>       best of the N random edits by the score of the whole motion;  w<N>: every window takes its knots from the random edit with the best window score
All partial observations are completed by the same Gaussian prior (mean and covariance of y_j/|y_j| over other motions).
usage: info.py first m T out resp rounds arm ...   (arm = name[:sg=..,rho=..,rnd=..])"""
import sys; A=sys.argv; sys.argv=['x']; from core4 import *; sys.argv=A
WLG=(1.,3.); LAMS=(.003,.03,.3); CJ=3.
class Info(Ed):
    def obs(s,R,sel,hh,PO):
        e,o,c=s.lin(R,sel[:,None].expand(-1,s.W),1,hh); return e[:,0],o[:,0],c
    def Y(s,e,o,PO): g=e+(PO@o[...,None])[...,0]; return torch.cat((WLG[0]**.5*e,WLG[1]**.5*g),-1)*torch.cat((s.L.ws,s.L.ws),1)
    def PO_(s,hh): return torch.einsum('ia,cwab->cwib',s.L.PW,s.L.heads(hh))
def prior(E,Q,U=None):
    """mean and covariance of y/|y| over the windows of replays of other motions (columns 420..839 and 0..419 are heading axes)"""
    a=E.Q,E.m,E.h; E.Q=Q; E.m=len(Q); E.h=head(Q[:,20*torch.arange(E.W,device=D)]); cl=torch.arange(E.m,device=D); R=E.sims(cl,torch.zeros(E.m,E.G,35,device=D),991); e,o,c=E.obs(R,cl,E.h,None); y=E.Y(e,o,E.PO_(E.h)); ok=(c['bw'][:,0]==0); y=y[ok]; z=y/y.norm(dim=1,keepdim=True).clamp(min=1e-6); m=z.mean(0); C=(z-m).T@(z-m)/len(z); E.Q,E.m,E.h=a; E.OO.clear(); print('prior windows',len(z),'|mean|^2',round(float(m.square().sum()),3),flush=True); return m,C+1e-5*C.diagonal().mean()*torch.eye(840,device=D)
def asm(L,v):
    c,W=v.shape[:2]; gg=torch.zeros(c,L.N+1,device=D)
    for j in range(W): i=L.ix[j]; gg.index_put_((torch.arange(c,device=D)[:,None],i[None]),v[:,j],accumulate=True)
    return gg[:,:L.n]+(L.Z.transpose(1,2)@gg[:,L.n:L.N,None])[...,0]
if __name__=='__main__':
    first,m,T=map(int,A[1:4]); out,resp,rounds=A[4],A[5],int(A[6]); arms=A[7:]; Q=other(os.environ['SRC'],first,m,T); Q=ema(Q) if HG else Q; E=Info(Q,resp); W,G=E.W,E.G; Qp=other(os.environ.get('PSRC','../lafan_g1_20261227/lafA.npz'),40,40,T); Qp=ema(Qp) if HG else Qp; m0,C0=prior(E,Qp)
    par=[dict([('nm',a.split(':')[0]),('sg',1.),('rho',.1)]+[(k,float(v)) for k,v in (x.split('=') for x in (a.split(':')[1].split(',') if ':' in a else []))]) for a in arms]; na=len(arms); U=torch.zeros(na,m,G,35,device=D); used=torch.zeros(na); hist=[]; M=2; kindq={}
    nq=[int(p['nm'][1:]) if p['nm'][0] in 'sSbw' else 0 for p in par]; mx=max(nq); gen=torch.Generator(device=D).manual_seed(int(os.environ.get('SEED','5'))); evC=torch.linalg.eigh(C0+m0[:,None]*m0[None])[1].flip(1)
    tab={a:[] for a in arms}; cl=torch.arange(m,device=D); RD=torch.linalg.qr(torch.randn(840,64,device=D,generator=gen))[0]
    for rd in range(rounds):
        mid=cl.repeat(na); R=E.sims(mid,U.flatten(0,1),100+rd); sc0=E.wsc(R).view(na,m); PROBE=torch.zeros(na,m,max(mx,1),G,35,device=D); keep={}; Xs=torch.zeros(na,m,3,G,35,device=D)
        tab_=[torch.exp(R['glob'].view(na,m).log().mean(1))]; hh=E.h[mid]; e,o,c=E.obs(R,torch.arange(na*m,device=D),hh,None); PO=E.PO_(hh); y=E.Y(e,o,PO); bw=c['bw'][:,0]; om=1/y.norm(dim=2).clamp(min=.02)*(1-bw)
        def model(ix):
            cc={k:v[ix] for k,v in c.items()}; E.L.build(E.response(cc,mid[ix]),hh[ix],cc['sat']); L=E.L; H,gv=L.normal(e[ix],o[ix],WLG[0]*om[ix],WLG[1]*om[ix]); return L,H,gv
        lamv=lambda l:(l*torch.cat((torch.ones(6,device=D),CJ*torch.ones(29,device=D))))[None].expand(G,-1).flatten()
        # random edits of the score learners, drawn from the damped inverse Hessian around the current command
        for i,p in enumerate(par):
            if not nq[i]: continue
            for x in range(0,m,8):
                ix=torch.arange(x,min(x+8,m),device=D); I=i*m+ix; z_=lambda n:torch.randn(len(ix),nq[i],n,device=D,generator=gen)
                if p.get('nd',0): # like the tuned search: every window moves its two knots along the nd leading response directions
                    nd=int(p['nd']); B=E.response({k:v[I] for k,v in c.items()},ix)[:,:,105:175]; V_=torch.linalg.eigh(B@B.transpose(2,3))[1].flip(3)[...,:nd]; x_=torch.einsum('cwij,cnwj->cnwi',V_,z_(W*nd).view(len(ix),nq[i],W,nd)*p['sg']).view(len(ix),nq[i],W,2,35).clone(); x_[...,:2]=torch.einsum('cwab,cnwka->cnwkb',E.L.heads(hh[I]),x_[...,:2].clone()); kn=2*torch.arange(W,device=D)[:,None]+torch.tensor([1,2],device=D); X=torch.zeros(len(ix),nq[i],G,35,device=D); X[:,:,kn]=x_; PROBE[i,ix,:nq[i]]=X; continue
                L,H,_=model(I); H=H+torch.diag(lamv(LAMS[1])); C=torch.linalg.cholesky(H.double()+1e-6*H.diagonal(dim1=1,dim2=2).mean(1)[:,None,None]*torch.eye(L.n,device=D)); X=torch.linalg.solve_triangular(C.transpose(1,2),z_(L.n).double().transpose(1,2),upper=True).transpose(1,2).float(); PROBE[i,ix,:nq[i]]=(X*p['sg']).view(len(ix),nq[i],G,35)
        DG=torch.full((na,m),float('nan'),device=D); act=[(i,j) for i in range(na) for j in range(nq[i])]; SP={}
        if act:
            BL=8*na if na>4 else 40
            for x in range(0,len(act),BL):
                b=act[x:x+BL]; b=b+[b[0]]*(BL-len(b)) if len(act)>BL else b; ii=torch.tensor([v[0] for v in b],device=D); jj=torch.tensor([v[1] for v in b],device=D); V=(U[ii]+PROBE[ii,:,jj]*SC_).flatten(0,1); Rp=E.sims(cl.repeat(len(b)),V,1000*(rd+1)+x); h2=E.h[cl.repeat(len(b))]; e2,o2,c2=E.obs(Rp,torch.arange(len(V),device=D),h2,None); y2=E.Y(e2,o2,E.PO_(h2)).square().view(len(b),m,W,2,420).sum(4); w2=E.wsc(Rp).view(len(b),m); b2=c2['bw'][:,0].view(len(b),m,W); ws2=E.wsw(Rp).view(len(b),m,W)
                for k,v in enumerate(b): SP.setdefault(v,(y2[k],w2[k],b2[k],ws2[k]))
        for i,p in enumerate(par):
            nm=p['nm']; q=nq[i]; used[i]+=1+q+(0 if nm[0]=='b' else 3*M)
            for x in range(0,m,8):
                ix=torch.arange(x,min(x+8,m),device=D); I=i*m+ix; k=len(ix)
                if nm[0] in 'bw':
                    S=torch.stack([SP[(i,j)][1 if nm[0]=='b' else 3][ix] for j in range(q)],1); P=PROBE[i,ix,:q]
                    if nm[0]=='b': X=P[torch.arange(k,device=D),S.argmin(1)][:,None].expand(-1,3,-1,-1)
                    else: j=torch.cat((E.wsw(R).view(na,m,W)[i,ix][:,None],S),1); j=(j+torch.cat((j[:,:,1:],j[:,:,-1:]),2)).argmin(1); P=torch.cat((0*P[:,:1],P),1); wk=(torch.arange(G,device=D)//2).clamp(max=W-1); X=P[torch.arange(k,device=D)[:,None],j[:,wk],torch.arange(G,device=D)[None]][:,None]*torch.tensor([.5,1.,1.],device=D).view(1,3,1,1)
                    Xs[i,ix]=X; continue
                L,H,_=model(I); yy=y[I]; nr=yy.norm(dim=2,keepdim=True); Jl=torch.cat((L.Ax.flatten(2,3),L.Af.flatten(2,3),torch.zeros(k,W,2,420,device=D)),2); Jg=Jl.clone(); Jg[:,:,296:]=L.PO.transpose(2,3); J=torch.cat((WLG[0]**.5*Jl,WLG[1]**.5*Jg),3)*torch.cat((L.ws,L.ws),1)[None,:,None]; mb=nr*m0; Cb=C0
                if nm=='vec': yh=yy
                elif nm=='zero': yh=mb
                elif nm=='off' or nm[0] in 'JER':
                    if nm=='off': PV=torch.cat((torch.zeros(k,W,2,420,device=D),L.PO.transpose(2,3)*L.ws[None,:,None]),3); PV=torch.linalg.qr(PV.transpose(2,3))[0]
                    elif nm[0]=='J':
                        r=int(nm[1:]); PV=torch.zeros(k,W,840,r,device=D)
                        for a_ in range(k):
                            B=torch.linalg.cholesky((H[a_]+torch.diag(lamv(LAMS[1]))).double()).float(); SS=torch.zeros(W*298,L.N+1,device=D); SS[torch.arange(W*298,device=D),L.ix.flatten()]=1.; Sx=SS[:,:L.n]+SS[:,L.n:L.N]@L.Z[a_]; Ti=torch.linalg.solve_triangular(B,Sx.T,upper=False).T.reshape(W,298,-1); Pj=Ti@Ti.transpose(1,2); Kj=J[a_].transpose(1,2)@Pj@J[a_]; PV[a_]=torch.linalg.eigh(Kj.double().cpu())[1].to(Kj).flip(2)[:,:,:r]
                    else: PV=(evC if nm[0]=='E' else RD)[:,:int(nm[1:])][None,None].expand(k,W,-1,-1)
                    CV=Cb@PV; S_=PV.transpose(2,3)@CV; S_=S_+1e-4*S_.diagonal(dim1=2,dim2=3).mean(2)[...,None,None]*torch.eye(S_.shape[-1],device=D); yh=mb+(CV@torch.linalg.solve(S_,(PV.transpose(2,3)@(yy-mb)[...,None])))[...,0]
                else: # scores: y_j from |y_j+J_j x|^2 - |y_j|^2 - |J_j x|^2 = 2 (J_j x)' y_j + noise
                    P=PROBE[i,ix,:q]; de,do=L.predict(P); dy=torch.stack([E.Y(de[:,j],do[:,j],L.PO) for j in range(q)],2); s0=nr[...,0]**2; h_=lambda v:v.square().view(*v.shape[:-1],2,420).sum(-1); s2=h_(yy); ob=torch.stack([SP[(i,j)][0][ix] for j in range(q)],2)-s2[:,:,None]-h_(dy); fb=torch.stack([SP[(i,j)][2][ix] for j in range(q)],2)
                    if nm[0]=='s': # two scores per window: start-reset and global
                        F=2*dy.view(k,W,q,2,420); F=torch.cat((torch.cat((F[...,0,:],torch.zeros_like(F[...,0,:])),-1),torch.cat((torch.zeros_like(F[...,1,:]),F[...,1,:]),-1)),2); ob_=torch.cat((ob[...,0],ob[...,1]),2); nv=((p['rho']*(s2[:,:,None]+h_(dy)))**2)*(1+1e6*fb[...,None]); nv=torch.cat((nv[...,0],nv[...,1]),2); CF=F@Cb*s0[...,None,None]; S_=CF@F.transpose(2,3)+torch.diag_embed(nv+1e-6*s0[...,None]**2); yh=mb+(CF.transpose(2,3)@torch.linalg.solve(S_,(ob_-(F@mb[...,None])[...,0])[...,None]))[...,0]
                    else: # whole-motion score: sum over the windows (weights of the cost)
                        w_=om[I]*(1-fb.amax(2)); F=2*dy*w_[...,None,None]; CF=F@Cb*s0[...,None,None]; Ks=(CF@F.transpose(2,3)).sum(1); ns=(p['rho']*((s0[...,None]+dy.square().sum(3))*w_[...,None]).square().sum(1).sqrt())**2; r_=((ob.sum(3)-(F@mb[...,None])[...,0]/w_[...,None].clamp(min=1e-9))*w_[...,None]).sum(1); yh=mb+(CF.transpose(2,3)@torch.linalg.solve(Ks+torch.diag_embed(ns),r_[...,None])[:,None])[...,0]
                ga=lambda v:asm(L,(J@(om[I][...,None]*v)[...,None])[...,0]); Hd=H+torch.diag(lamv(LAMS[1])); C_=torch.linalg.cholesky(Hd); g1,g2=ga(yy),ga(yh); d_=lambda g:(g*torch.cholesky_solve(g[:,:,None],C_)[...,0]).sum(1); DG[i,ix]=d_(g2-g1)/d_(g1)
                if nm[0]=='s' and q: tr_=(2*dy@yy[...,None])[...,0]; g_=(fb<1)&(om[I][...,None]>0); a1,b1=(ob.sum(3)/s0[...,None])[g_],(tr_/s0[...,None])[g_]; print(f'   {p} probes: |Jx|^2/|y|^2 median {float((dy.square().sum(3)/s0[...,None])[g_].median()):.3f}  signal rms {float(b1.square().mean().sqrt()):.3f} median {float(b1.abs().median()):.3f}  noise median {float((a1-b1).abs().median()):.3f}  rank corr {float(torch.corrcoef(torch.stack((a1.argsort().argsort().float(),b1.argsort().argsort().float())))[0,1]):.2f}',flush=True)
                gv=asm(L,(J@(om[I][...,None]*yh)[...,None])[...,0]); lm=torch.tensor(LAMS,device=D)[None,:,None].expand(k,-1,G); X=L.solve(H,gv,lm,torch.cat((torch.ones(6,device=D),CJ*torch.ones(29,device=D)))[None].expand(k,-1)); sh=X.square().mean(3,keepdim=True).sqrt(); X=X*(.5/sh.clamp(min=.5)); Xs[i,ix]=X
        print('   gap left after an ideal quadratic step (median over motions)',' '.join(f'{a} {float(DG[i].nanmedian()):.3f}' for i,a in enumerate(arms)),flush=True)
        V=(U[:,:,None]+Xs*SC_)[:,:,:,None].expand(-1,-1,-1,M,-1,-1); R=E.sims(cl.repeat(na).repeat_interleave(3*M),V.flatten(0,3),100*(rd+1)+7); s_=E.wsc(R).view(na,m,3,M).mean(3); v,j=s_.min(2); kb=v<sc0; U=torch.where(kb[:,:,None,None],U+Xs[torch.arange(na,device=D)[:,None],cl[None],j]*SC_,U); print('round',rd+1,'unedited/current',[round(float(v),1) for v in tab_[0]],'steps kept',[round(float(v),2) for v in kb.float().mean(1)],flush=True)
        R_=judge(Q,[f'{a} round {rd+1} replays {int(used[i])}' for i,a in enumerate(arms)],U,[0.]*na,[int(used[i])*20*m*W for i in range(na)],8); f_=out+'.json'; O=json.load(open(f_)) if os.path.exists(f_) else {}; O.update(R_); json.dump(O,open(f_,'w')); E.OO.clear(); torch.cuda.empty_cache()
    print('JOB_OK')