"""random search as lossy coding of the best edit (design probe). Source: u = -G A e, G = (AA'+diag n)^-1, distortion (x-u)'(AA'+diag n)(x-u).
Codebook at N draws = output law of the optimal test channel at rate ln N (reverse water-filling), per window, fixed BEFORE any edited rollout.
arms:  usual (N(0,I)), matched (pooled step covariance x rms error), rd0 (codebook before the error trajectory: prior covariance of e from training windows x cost of the unedited run),
       stepiso (around the step, N(0,.25 I): the present polish), rd1 (around the step, codebook for the mismatch noise the step itself creates)
usage: cb.py first m Tclip T out K      env TRK=h"""
import os,sys,glob; P_='/data/private/user8/opensource/icml_exec_rate/'; sys.path[:0]=[P_+'pilot22',P_+'pilot20']; ARG=sys.argv; sys.argv=['x','r','n','o']; cwd=os.getcwd(); os.chdir(P_+'pilot22')
from chan3 import Chan,stats,gid,OH; from riv import order; from rn import RN; from rj import *; from gd import context
sys.argv=ARG; first,m,TC,T=map(int,sys.argv[1:5]); out=cwd+'/'+sys.argv[5]; K=int(sys.argv[6]); HG=os.environ.get('TRK')=='h'
if HG: sys.path.insert(0,P_+'pilot11'); from hg import HTTC,ema; TTC=HTTC
Q_=fresh(first,m,TC); Q_=(ema(Q_) if HG else Q_)[:,:T]; m=len(Q_); W=len(range(0,T-1,20)); Z=torch.load('c4h.pt' if HG else 'c4.pt',weights_only=False); C=Z['C']; PHI=Z['phi']; net=RN(C,Z['resp']['r']).to(D); net.load_state_dict(Z['resp']['net']); net.eval()
k_=Chan(C,False).to(D); k_.load_state_dict(Z['model']['k']); k_.eval(); Cg,Cw=Z['model']['Cg'].to(D),Z['model']['Cw'].to(D); LAM=float(os.environ.get('LAM','1e-4'))
Ns=[2**j for j in range(int(np.log2(K))+1)]; RT=[4,16,64,256]; NB=min(128,max(1,6000//W)); o1,oN=TTC(W),TTC(W*NB); t0=time.time(); I=torch.eye(140,device=D); MM=torch.load(('mh' if HG else 'mm')+'.pt').to(D)
def prior():
    """second moment of e/|e| over training windows (unedited runs)"""
    f=cwd+('/prh.pt' if HG else '/pr.pt')
    if os.path.exists(f): return torch.load(f).to(D)
    S=torch.zeros(420,420,device=D,dtype=torch.double); n=0
    for g in sorted(glob.glob(('rdh' if HG else '../pilot20/rd')+'/*.pt')):
        z=torch.load(g); e=(z[2][z[3]%100==0][:,0].float()/30).to(D); e=(e/e.norm(dim=1,keepdim=True).clamp(min=1e-3)).double(); S+=e.T@e; n+=len(e)
    S=(S/n).float(); torch.save(S.cpu(),f); return S
SE=prior()
@torch.no_grad()
def chan(cx,A,e0):
    """per window: effective response and noise power per unit squared edit in each coordinate at the scale of a typical step"""
    s2,rh,ga=k_(cx,stats(A,e0,Cw)); a=(k_.la-k_.la.mean()).exp()[gid].sqrt(); cn=k_.lc.exp(); return A*ga.sqrt()[:,None,None]*a[None,:,None],s2,cn
def noise(x,s2,cn):
    """covariance factor inputs: power of the mismatch noise made by edit x [W,140] and its covariance"""
    P=x.square()@OH; xe=(P@cn).clamp(min=1e-12); s=s2/(1+xe/k_.lk.exp()); return torch.einsum('wg,gab->wab',P*cn/xe[:,None],Cg)*(xe*s)[:,None,None],xe,s
def wf(H,Su,R):
    """reverse water-filling: source covariance Su, distortion matrix H, rate R nats -> square root factor of the codebook covariance [W,140,140] (rows = directions), open directions"""
    l,V=torch.linalg.eigh(H.double()); l=l.clamp(min=1e-12); h=(V*l.sqrt()[:,None])@V.transpose(1,2); hi=(V/l.sqrt()[:,None])@V.transpose(1,2); M=h@Su.double()@h; t,B=torch.linalg.eigh((M+M.transpose(1,2))/2); t=t.clamp(min=1e-18); lo,up=t.min(1).values.log()-5,t.max(1).values.log()
    for _ in range(60): md=(lo+up)/2; r=(.5*(t.log()-md[:,None]).clamp(min=0)).sum(1); big=r>R; lo=torch.where(big,md,lo); up=torch.where(big,up,md)
    th=up.exp()[:,None]; v=(t-th).clamp(min=0); return ((hi@B)*v.sqrt()[:,None]).transpose(1,2).float(),(v>0).sum(1),(torch.minimum(t,th)).sum(1).float()
for ci in range(m):
    torch.manual_seed(ci); Q=Q_[ci:ci+1]; w1=Win(o1,Q,1); ar=torch.arange(W,device=D); U=torch.zeros(1,w1.G,35,device=D); z1=torch.zeros(W,1,w1.k,35,device=D); w1.settle(U,11); S0=w1.S; _,E=runx(w1,U,z1); e0=E[:,0]*WV.sqrt(); J0=e0.square().sum(1); g_=torch.Generator(device=D).manual_seed(500+ci); rec={}; w=Win(oN,Q,NB)
    with torch.no_grad(): cx=context(o1,w1,U,S0); A=net(cx)/30
    def simu(x,full=False):
        n=x.shape[1]; x=torch.cat((x,x[:,:1].expand(-1,NB-n,-1)),1); z=torch.cat((torch.zeros(W,NB,35,device=D),x),2).view(W,NB,w1.k,35); w.S=sub(S0,ar.repeat_interleave(NB)); _,E=runx(w,U,rotxy(z,w1.h,True)*SC_); E=E*WV.sqrt(); return E[:,:n] if full else E.square().sum(2)[:,:n]
    def curve(ctr,R): return order(torch.cat([simu(ctr[:,None]+torch.randn(W,NB,R.shape[-2],device=D,generator=g_)@R) for _ in range((K+NB-1)//NB)],1)[:,:K],Ns).cpu()
    xs=-torch.linalg.solve(A@A.transpose(1,2)+LAM*I,A@e0[:,:,None])[:,:,0]; Ae,s2,cn=chan(cx,A,e0); xt=xs; Cz,xe,s=noise(xs,s2,cn)
    tr=(k_.lc.exp()[None]*s[:,None])@OH.T if False else (cn[None]*s[:,None])[:,gid]*Cg.diagonal(dim1=1,dim2=2).sum(1)[gid][None]; H=Ae@Ae.transpose(1,2)+torch.diag_embed(tr); G=torch.linalg.solve(H,Ae) # n: noise power per unit squared edit
    Su0=G@(SE[None]*J0[:,None,None])@G.transpose(1,2); res=e0+(xs[:,None]@A)[:,0]; Su1=G@Cz@G.transpose(1,2); ctr0=torch.zeros_like(xs); zero=torch.zeros(W,1,device=D)
    rec['usual']=curve(ctr0,I); rec['matched']=curve(ctr0,MM[None]*J0.sqrt()[:,None,None]); rec['stepiso']=curve(xs,.5*I); op={}
    for n in RT:
        for nm,Su,ct in (('rd0',Su0,ctr0),('rd1',Su1,xs)): R,k,dd=wf(H,Su,np.log(n)); rec[f'{nm}:{n}']=curve(ct,R); op[f'{nm}:{n}']=(k.cpu(),dd.cpu())
    torch.save(dict(rec=rec,step=simu(xs[:,None])[:,0].cpu(),J0=J0.cpu(),op=op,Ns=Ns,xs=xs.cpu()),f'{out}_{ci:02d}.pt'); print(ci,f's {time.time()-t0:.0f}',flush=True)
print('JOB_OK')
