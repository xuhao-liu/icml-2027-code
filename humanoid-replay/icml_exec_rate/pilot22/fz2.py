"""frozen forecast test (PROTOCOL.md). All forecasts of a clip are computed and written to disk BEFORE its first edited rollout.
usage: fz2.py first m Tclip T out draws       env: TRK=h second tracker; RESP NZ CR RD RV model files
channel: e(x) = (1-rho) e0 + x A(c) + |x| s(c) (sqrt(phi) w_c + sqrt(1-phi) w)"""
import os,sys,glob; P_='/data/private/user8/opensource/icml_exec_rate/'; sys.path[:0]=[P_+'pilot22',P_+'pilot20']; os.chdir(P_+'pilot22'); ARG=sys.argv; sys.argv=['x','r','n','o']
from chan2 import Head2,stats; from riv import MLP,order; from rj import *; from gd import context; from rn import loadnet as ln
sys.argv=ARG
if __name__=='__main__':
    first,m,TC,T=map(int,sys.argv[1:5]); out=sys.argv[5]; K=int(sys.argv[6]); HG=os.environ.get('TRK')=='h'
    if HG: sys.path.insert(0,P_+'pilot11'); from hg import HTTC,ema; TTC=HTTC
    Q_=fresh(first,m,TC); Q_=(ema(Q_) if HG else Q_)[:,:T]; m=len(Q_); W=len(range(0,T-1,20)); g_e=lambda k,d:os.environ.get(k,d); net=ln(g_e('RESP','../pilot20/rnw.pt')); CH=torch.load(g_e('NZ','c3.pt')); PHI=float(CH['phi']); HD=Head2(CH['C']).to(D); HD.load_state_dict(CH['head']); HD.eval(); Cw=CH['Cw'].to(D).float(); lw,Vw=torch.linalg.eigh(Cw); Cg=CH['Cg'].to(D).float(); gid=CH['gid'].to(D); cg_=Cg.diagonal(dim1=1,dim2=2).sum(1); cx_=cg_[gid]; rv=torch.load(g_e('RV','rv.pt')); FC=torch.load(g_e('FC','fc.pt')); Af=FC['A'].to(D); R2,R3=MLP(rv['C'],2).to(D),MLP(rv['C'],3).to(D); R2.load_state_dict(rv['two']); R3.load_state_dict(rv['curve']); R2.eval(); R3.eval()
    @torch.no_grad()
    def M(c): return net(c)/30
    xs=[]
    for f_ in sorted(glob.glob(g_e('RD','../pilot20/rd')+'/*.pt')):
        z_=torch.load(f_); ok=((z_[3]//100)%20==7)&(z_[3]%100==0)
        for c,e in zip(z_[0][ok].split(256),(z_[2][ok][:,0].float()/30).split(256)): A=M(c.to(D)); e=e.to(D); xs.append(-torch.linalg.solve(A@A.transpose(1,2)+1e-3*torch.eye(140,device=D),A@e[:,:,None])[:,:,0]/e.norm(dim=1,keepdim=True).clamp(min=1e-3))
    xs=torch.cat(xs); l,V=torch.linalg.eigh(xs.T@xs/len(xs)); Rm=(V*l.clamp(min=0).sqrt()).T
    # proposals: x = r Rt (times the window's rms error for 'matched'); the last two were never used in design
    I=torch.eye(140,device=D); leg=torch.zeros(35,device=D); leg[6:18]=1.; con=torch.zeros(140,140,device=D)
    for k in range(4): con[:35,k*35:k*35+35]=torch.eye(35,device=D)
    arm=torch.zeros(35,device=D); arm[18:]=1.; fst=torch.zeros(140,140,device=D); fst[:35,:35]=2*torch.eye(35,device=D)
    PR={'usual':(I,0),'half':(.5*I,0),'matched':(Rm,1),**({'arms':(1.5*torch.diag(arm.repeat(4)),0),'first':(fst,0)} if os.environ.get('DES') else {'legs':(1.5*torch.diag(leg.repeat(4)),0),'constant':(con,0)})}
    Ns=[2**k for k in range(int(np.log2(K))+1)]; NB=1 if os.environ.get('ONLY') else min(128,max(1,6000//W)); o1,oN=TTC(W),TTC(W*NB); t0=time.time(); FR=[.9,.75,.6,.45,.3]; LS=[1e-4,3e-4,1e-3]
    def rate(mu,S,d):
        """C=|y|^2, y ~ N(mu,S) per row: [n,420],[n,420,420], targets d [n,F] -> rate R(d) in bits and the refined bits -log2 P(C<=d) (Bahadur-Rao), 0 where d >= mean"""
        l,V=torch.linalg.eigh(S.double()); l=l.clamp(min=0); b=(V.transpose(1,2)@mu.double()[:,:,None])[:,:,0].square(); out=[]
        for j in range(d.shape[1]):
            t=d[:,j].double(); f=lambda q:(l/(1+2*q*l)+b/(1+2*q*l).square()).sum(1); lo=torch.full((len(mu),1),-15.,device=D,dtype=torch.double); hi=torch.full_like(lo,20.)
            for _ in range(60): md=(lo+hi)/2; hit=f(md.exp())[:,None]>t[:,None]; lo,hi=torch.where(hit,md,lo),torch.where(hit,hi,md)
            q=lo.exp(); u=1+2*q*l; lm=-.5*u.log().sum(1)-(q[:,0]*(b/u).sum(1)); R=-(q[:,0]*t)-lm; Va=(2*l.square()/u.square()+4*l*b/u**3).sum(1); br=R+torch.log(q[:,0]*(2*np.pi*Va).sqrt()+1); easy=t>=f(torch.zeros_like(q)); out.append(torch.stack((torch.where(easy,torch.zeros_like(R),R.clamp(min=0)),torch.where(easy,torch.zeros_like(R),br.clamp(min=0))),1)/np.log(2))
        return torch.stack(out,1).float() # [n,F,2]
    for ci in range(m):
        torch.manual_seed(ci); Q=Q_[ci:ci+1]; w1=Win(o1,Q,1); w=Win(oN,Q,NB); ar=torch.arange(W,device=D); U=torch.zeros(1,w1.G,35,device=D); z1=torch.zeros(W,1,w1.k,35,device=D); w1.settle(U,11); S0=w1.S; _,E=runx(w1,U,z1); e0=E[:,0]*WV.sqrt(); J0=e0.square().sum(1); g_=torch.Generator(device=D).manual_seed(500+ci); gm=torch.Generator(device=D).manual_seed(900+ci)
        def riv(x2):
            p2=R2(cx,J0,x2); m_=p2[:,0]+torch.log(J0+1e-5)+rv['bias']; z=torch.randn(W,16,1024,device=D,generator=gm)*p2[:,1].exp()[:,None,None]+m_[:,None,None]+rv['tau']*torch.randn(W,16,1,device=D,generator=gm); yl=z.exp(); f2=torch.stack([order(yl[:,j],Ns) for j in range(16)]).mean(0); b2=(yl[...,None]<=d[:,None,None]).float().mean((1,2)); p3=R3(cx,J0,x2); nn_=torch.log2(torch.tensor(Ns,dtype=torch.float,device=D)); f3=J0[:,None]*torch.exp(p3[:,:1]+p3[:,1:2]*nn_+p3[:,2:]*nn_*nn_/5); return f2,b2,f3
        with torch.no_grad():
            cx=context(o1,w1,U,S0); A=M(cx); s2,rh,ga=HD(cx,stats(A,e0,Cw)); s=s2.sqrt(); Aq=A*ga.sqrt()[:,None,None]; d=J0[:,None]*torch.tensor(FR,device=D); F={}
            for nm,(Rt,sc) in PR.items():
                sw=J0.sqrt() if sc else torch.ones(W,device=D); pw=Rt.square().sum(0); x2o=sw.square()*pw.sum(); x2=sw.square()*(pw*cx_).sum(); CwP=(Cg*torch.zeros(12,device=D).index_add(0,gid,pw)[:,None,None]).sum(0)/(pw*cx_).sum(); lp,Vp=torch.linalg.eigh(CwP); Lw=Vp*lp.clamp(min=0).sqrt(); B=(Rt@Aq)*sw[:,None,None]; shr=1-rh*x2/(35.+x2); fc=[];bits=[]
                for rep in range(8): # shared noise
                    wc=(torch.randn(W,420,device=D,generator=gm)@Lw.T)*(PHI*x2).sqrt()[:,None]*s[:,None]; mu=e0*shr[:,None]+wc; r=torch.randn(W,max(K,1024),140,device=D,generator=gm); x=(r@Rt)*sw[:,None,None]; n_=(x.square()*cx_).sum(2,keepdim=True).sqrt(); wi=(torch.randn(W,x.shape[1],420,device=D,generator=gm)@Lw.T)*n_*(s*(1-PHI)**.5)[:,None,None]; y=(mu[:,None]+x@Aq+wi).square().sum(2); fc.append(order(y,Ns)); S=B.transpose(1,2)@B+CwP*(x2*s.square()*(1-PHI))[:,None,None]; bits.append(torch.cat((rate(mu,S,d),((y[:,:,None]<=d[:,None]).float().mean(1))[:,:,None]),2))
                bits=torch.stack(bits); q=2.**(-bits[...,:2]); f2,b2,f3=riv(x2o); f2e,b2e,f3e=riv(x2)
                w0=(torch.randn(W,1,420,device=D,generator=gm)@Lw.T)*(PHI*x2*FC['s2']).sqrt()[:,None,None]; r=torch.randn(W,max(K,1024),140,device=D,generator=gm); x=(r@Rt)*sw[:,None,None]; y=((e0*shr[:,None])[:,None]+w0+x@Af+(torch.randn(W,x.shape[1],420,device=D,generator=gm)@Lw.T)*(x.square()*cx_).sum(2,keepdim=True).sqrt()*(FC['s2']*(1-PHI))**.5).square().sum(2); f4=order(y,Ns); p4=(y[:,:,None]<=d[:,None]).float().mean(1)
                F[nm]=dict(free=f4,p_free=p4,model=torch.stack(fc).mean(0),p_rate=q[...,0].mean(0),p_refined=q[...,1].mean(0),p_draws=bits[...,2].mean(0),two=f2,p_two=b2,curve=f3,twoe=f2e,p_twoe=b2e,curvee=f3e,x2=x2o,x2e=x2)
            st=torch.stack([-torch.linalg.solve(A@A.transpose(1,2)+l_*I,A@e0[:,:,None])[:,:,0] for l_ in LS],1)
        cp=lambda q:{k:(v.cpu() if torch.is_tensor(v) else v) for k,v in q.items()}; torch.save(dict(F={k:cp(v) for k,v in F.items()},J0=J0.cpu(),Ns=Ns,FR=FR,x2=st.square().sum(2).cpu()),f'{out}_{ci:02d}_forecast.pt')
        if os.environ.get('ONLY'): continue
        torch.cuda.empty_cache()
        def simu(x):
            n=x.shape[1]; x=torch.cat((x,x[:,:1].expand(-1,NB-n,-1)),1); z=torch.cat((torch.zeros(W,NB,35,device=D),x),2).view(W,NB,w1.k,35); w.S=sub(S0,ar.repeat_interleave(NB)); _,E=runx(w,U,rotxy(z,w1.h,True)*SC_); return (E*WV.sqrt()).square().sum(2)[:,:n]
        Y={}
        for nm,(Rt,sc) in PR.items(): sw=J0.sqrt() if sc else torch.ones(W,device=D); Y[nm]=torch.cat([simu((torch.randn(W,NB,140,device=D,generator=g_)@Rt)*sw[:,None,None]) for _ in range((K+NB-1)//NB)],1)[:,:K].cpu()
        torch.save(dict(Y=Y,step=simu(st).cpu()),f'{out}_{ci:02d}_measured.pt'); print(ci,f's {time.time()-t0:.0f}',flush=True)
    print('JOB_OK')
