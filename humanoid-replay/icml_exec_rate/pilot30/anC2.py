"""after test T: (1) exact best-of-N on the measured quadratic of every window and arm against theorem 1(a) as an equality; (2) ONE quadratic per window for both correlated arms (least squares on the pooled draws, nonnegative), used for with, against and, never fitted, the independent arm. usage: anC.py H T"""
import sys,glob,torch,numpy as np; from psd import psd; torch.set_num_threads(24)
exec(open('refL3_fc.py').read().split('def tilt')[1].join(['def tilt','']))
Hs=[torch.load(f,weights_only=False) for f in sorted(glob.glob(sys.argv[1]+'_[0-9][0-9].pt'))]; Ts=[torch.load(f,weights_only=False) for f in sorted(glob.glob(sys.argv[2]+'_[0-9][0-9].pt'))][:len(Hs)]; Hs=Hs[:len(Ts)]; ok=[a['J0']<.1 for a in Ts]; who=np.concatenate([[i]*int(o.sum()) for i,o in enumerate(ok)]); Ns=[2**j for j in range(13)]; n=len(Hs); k=8
J=torch.cat([a['J0'][o] for a,o in zip(Hs,ok)]).double(); JT=torch.cat([a['J0'][o] for a,o in zip(Ts,ok)]).double(); G=(torch.cat([a['step'][o] for a,o in zip(Ts,ok)]).double()/JT).numpy(); W_=len(J); I=torch.eye(k).double()
g=lambda q,key:torch.cat([a['fit'][q][key][o] for a,o in zip(Hs,ok)]).double()
def Lof(q): # covariance root of the proposal in units of the marginal deviations, y = L z
    Gq=g(q,'G'); s=torch.sign(Gq[:,0]); assert bool((torch.sign(Gq)==s[:,:,None]*s[:,None,:]).all()); return torch.linalg.cholesky(.2*I+.8*s[:,:,None]*s[:,None,:])
Lq={q:Lof(q) for q in('with','against')}; Lq['none']=I.expand(W_,k,k)
def mat(c,b,H): S=torch.zeros(len(c),k+1,k+1).double(); S[:,0,0]=c; S[:,0,1:]=b/2; S[:,1:,0]=b/2; S[:,1:,1:]=H; return S
def blk(L): M=torch.zeros(len(L),k+1,k+1).double(); M[:,0,0]=1; M[:,1:,1:]=L; return M
free={q:mat(g(q,'c'),g(q,'b'),g(q,'H')) for q in('with','against')}; own={q:mat(*psd(g(q,'c'),g(q,'b'),g(q,'H'))[:3]) for q in free}
tr=lambda A:torch.diagonal(A,dim1=1,dim2=2).sum(1)
def dist(S,S0): d=S-S0; return (d[:,0,0]+tr(d[:,1:,1:]))**2+4*d[:,0,1:].square().sum(1)+2*d[:,1:,1:].square().sum((1,2))
def gr(d): t=d[:,0,0]+tr(d[:,1:,1:]); o=4*d.clone(); o[:,0,0]=2*t; o[:,1:,1:]+=2*t[:,None,None]*I; return o
def pool(it=6000):
    Lb=torch.linalg.cholesky((Lq['with']@Lq['with'].transpose(1,2)+Lq['against']@Lq['against'].transpose(1,2))/2); M={q:blk(torch.linalg.solve_triangular(Lb,Lq[q],upper=False)) for q in free}; sc=torch.stack([free[q].abs().amax((1,2)) for q in free]).amax(0)[:,None,None]; lip=sum(22*torch.linalg.matrix_norm(M[q],2)**4 for q in free)[:,None,None]
    f=lambda S:sum(M[q]@gr(M[q].transpose(1,2)@S@M[q]-free[q]/sc)@M[q].transpose(1,2) for q in free)
    def pr(S): l,V=torch.linalg.eigh((S+S.transpose(1,2))/2); return (V*l.clamp(min=0)[:,None])@V.transpose(1,2)
    x=pr(sum(torch.linalg.solve(M[q].transpose(1,2),torch.linalg.solve(M[q].transpose(1,2),free[q]/sc).transpose(1,2)) for q in free)/2); y=x; a=1.
    for i in range(it): x1=pr(y-f(y)/lip); a1=(1+(1+4*a*a)**.5)/2; y=x1+(a-1)/a1*(x1-x); d=float((x1-x).abs().max()); x,a=x1,a1
    B=blk(torch.linalg.inv(Lb)); return B.transpose(1,2)@(x*sc)@B,d
P,dl=pool(); l_,V_=torch.linalg.eigh(P[:,1:,1:]); fl_=float(sys.argv[3])*l_.mean(1,keepdim=True); print('eigenvalues of B raised %.3f'%float((l_<fl_).double().mean())); P=P.clone(); P[:,1:,1:]=(V_*torch.maximum(l_,fl_)[:,None])@V_.transpose(1,2); com={q:blk(Lq[q]).transpose(1,2)@P@blk(Lq[q]) for q in Lq}
def r2(S,q): v=(free[q][:,0,1:].square().sum(1)*4+2*free[q][:,1:,1:].square().sum((1,2))); r=g(q,'r2') ; vy=v/r; return 1-((1-r)*vy+dist(S,free[q]))/vy
print('clips',n,'windows',W_,'pooled fit, last change %.1e'%dl); [print(' R2 median',q,'free %.3f'%g(q,'r2').median(),'nonnegative %.3f'%r2(own[q],q).median(),'one cost for both arms %.3f'%r2(com[q],q).median()) for q in free]
def spec(S):
    p,V=torch.linalg.eigh(S[:,1:,1:]); p=torch.maximum(p,1e-12*p.clamp(min=0).mean(1,keepdim=True)); bv=(V.transpose(1,2)@(2*S[:,0,1:])[:,:,None])[:,:,0]; return p,bv.square()/(4*p),S[:,0,0]
def bound(S): p,u2,c=spec(S); return torch.stack([(c-u2.sum(1)+tilt(u2,p,float(np.log(N)-1+1/N)))/J for N in Ns],1).numpy()
def exact(S,L=32768,seed=0):
    p,u2,c=spec(S); f=c-u2.sum(1); i=torch.arange(L+1).double()/L; wt=torch.stack([(1-i[:-1])**N-(1-i[1:])**N for N in Ns]).float(); g_=torch.Generator().manual_seed(seed); o=[]
    for a in range(0,W_,20): z=torch.randn(len(p[a:a+20]),L,k,generator=g_); D=((z*p[a:a+20,None].sqrt().float()+u2[a:a+20,None].sqrt().float())**2).sum(2).sort(1).values; o.append((f[a:a+20,None]+(D@wt.T).double())/J[a:a+20,None])
    return torch.cat(o).numpy()
C={}
for q in Lq:
    C['m_'+q]=(torch.cat([a['meas'][q][o] for a,o in zip(Ts,ok)]).double()/JT[:,None]).numpy(); C['cb_'+q]=bound(com[q]); C['ce_'+q]=exact(com[q])
    if q in own: C['ob_'+q]=bound(own[q]); C['oe_'+q]=exact(own[q])
p={q:spec(com[q])[0] for q in free}; print('one cost: eigenvalues against/with, median of |ln ratio|, top two',[round(float((p['against'][:,-i]/p['with'][:,-i]).log().abs().median()),3) for i in(1,2)],'trace ratio',round(float((p['against'].sum(1)/p['with'].sum(1)).median()),3))
def nst(c,t):
    x=np.log(c); y=np.log(t)
    for i in range(len(c)-1):
        if x[i]>=y>=x[i+1]: return i+(x[i]-y)/(x[i]-x[i+1])
    return 0. if y>x[0] else 12.5
W=[np.flatnonzero(who==i) for i in range(n)]; r=np.random.default_rng(0); IX=[np.concatenate([W[i] for i in r.integers(0,n,n)]) for _ in range(1000)]; al=np.arange(W_); ci=lambda f:'%.2f [%.2f, %.2f]'%(f(al),*np.quantile([f(i) for i in IX],(.05,.95))); L=lambda key,i:np.log(C[key][i].mean(0))
for q in Lq:
    print(q,'N=1,16,256,4096'); [print('   ',{'m':'measured','ob':'own cost, bound','oe':'own cost, exact','cb':'one cost, bound','ce':'one cost, exact'}[t],C[t+'_'+q].mean(0)[::4].round(3),'bits',ci(lambda i:nst(C[t+'_'+q][i].mean(0),G[i].mean())),'' if t=='m' else 'curve error '+ci(lambda i:100*np.abs(L(t+'_'+q,i)-L('m_'+q,i)).mean())+' signed %.2f'%(100*(L(t+'_'+q,al)-L('m_'+q,al)).mean())) for t in('m','ob','oe','cb','ce') if t+'_'+q in C]
print('gap against - with x100',{t:ci(lambda i:100*(L(t+'_against',i)-L(t+'_with',i)).mean()) for t in('m','ob','oe','cb','ce')})
sp={q:spec(com[q]) for q in free}; D0={q:sp[q][1].sum(1) for q in free}; fc=sp['with'][2]-D0['with']; print('one cost: D(0) and floor equal in the arms up to %.1e'%float((D0['with']/D0['against']-1).abs().max()),'signed ln ratio of the top eigenvalue against/with, median %.3f'%float((sp['against'][0][:,-1]/sp['with'][0][:,-1]).log().median()),'share of D(0) on the top eigenvector',[round(float((sp[q][1][:,-1]/D0[q]).mean()),3) for q in free],'share of the trace',[round(float((sp[q][0][:,-1]/sp[q][0].sum(1)).mean()),3) for q in free],'floor/J0 %.3f'%float((fc/J).mean()))
def cur(s,a): return torch.stack([(fc+tilt(D0['with'][:,None]*sp[a][1]/D0[a][:,None],sp[s][0],float(np.log(N)-1+1/N)))/J for N in Ns],1).numpy()
E={s[0]+a[0]:cur(s,a) for s in free for a in free}; Le=lambda key,i:np.log(E[key][i].mean(0))
print('one cost, exchange x100: alignment only',ci(lambda i:50*((Le('wa',i)-Le('ww',i))+(Le('aa',i)-Le('aw',i))).mean()),'(both orders %.1f, %.1f)'%tuple(100*(Le(a,al)-Le(b,al)).mean() for a,b in(('wa','ww'),('aa','aw'))),'| spectrum only',ci(lambda i:50*((Le('aw',i)-Le('ww',i))+(Le('aa',i)-Le('wa',i))).mean()),'(both orders %.1f, %.1f)'%tuple(100*(Le(a,al)-Le(b,al)).mean() for a,b in(('aw','ww'),('aa','wa'))),'| mean over windows of |spectrum only| %.2f, |alignment only| %.2f'%tuple(100*np.abs(np.log(E[a])-np.log(E[b])).mean() for a,b in(('aw','ww'),('wa','ww'))))
import json; json.dump({key:v.mean(0).tolist() for key,v in C.items()}|{'G':float(G.mean())},open(sys.argv[1]+'_common2.json','w'))
