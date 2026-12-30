"""search with a designed proposal (design). usage: sh.py first m T out passes N arm ...
 diag:a        default independent spread times a, elites, spread re-estimated each pass (the present method for a=1)
 fix:a         default spread times a, kept
 wf:a[:d]      designed covariance times a^2, elites, spread times d^pass
 bay:a:r[:d]   designed covariance, Bayes estimate of the gradient under the pooled prior, step of length r in units of the proposal"""
import os,sys,time,json; sys.path[:0]=['/data/private/user8/opensource/icml_exec_rate/pilot20']; from cov import *; import wf
def root(S): l,V=torch.linalg.eigh(S); return V*l.clamp(min=0).sqrt()
def srch(o,Q,p,N,arm,ne,pr,warm=4,seed=0):
    x=arm.split(':'); w=Win(o,Q,N); o.g.manual_seed(seed); U=torch.zeros(w.m,w.G,35,device=D); w.settle(U,warm); C=[]; n=w.m*w.W; ar=torch.arange(n,device=D); sd=torch.ones(w.m,w.G,35,device=D); al=float(x[1]) if len(x)>1 else 1.; dec=float(x[{'wf':2,'bay':3}.get(x[0],9)]) if len(x)>{'wf':2,'bay':3}.get(x[0],9) else 1.
    for it in range(p+1):
        if x[0] in ('diag','fix'): z=torch.randn(n,N,w.k,35,device=D,generator=o.g)*w.free[:,None]*al*sd[w.mw[:,None],w.kn][:,None]
        else: z=(torch.randn(n,N,175,device=D,generator=o.g)@pr['R'].T).view(n,N,w.k,35)*al*dec**it
        z[:,0]=0.; c=w.run(U,rotxy(z,w.h,True)*SC_ if x[0] in ('wf','bay') else z*SC_); C.append(c.mean(-1)[:,0].view(w.m,w.W).cpu())
        if it==p: break
        y=score_cost(c)
        if x[0]!='bay':
            i=y.topk(ne,1,largest=False).indices; v=z[ar[:,None],i]; st=v.mean(1)
            if x[0]=='diag': s_=v.std(1,unbiased=False)/al; t=sd.clone(); ow=w.kn[:,1:w.ke+1]; t[w.mw[:,None],ow]=s_[:,1:w.ke+1].clamp(min=.1); sd=t
        else:
            X=z.flatten(2); X=X-X.mean(1,keepdim=True); yc=y-y.mean(1,keepdim=True); K=X@pr['G']@X.transpose(1,2); tr=K.diagonal(dim1=1,dim2=2).mean(1); K=K+(tr*pr['rho'])[:,None,None]*torch.eye(N,device=D); g=((torch.linalg.solve(K,yc[:,:,None])[:,:,0][:,None]@X)[:,0])@pr['G']; S=pr['S']*(al*dec**it)**2; u=g@S; st=(-float(x[2])*u/(g*u).sum(1,keepdim=True).clamp(min=1e-20).sqrt()).view(n,w.k,35)
        new=U[w.mw[:,None],w.kn]+(rotxy(st[:,None],w.h,True)[:,0] if x[0] in ('wf','bay') else st)*SC_; U=w.own(U,new)
    return torch.stack(C),U
def prior(files,N,ne):
    R,st=wf.load(files); lam,B=wf.basis(R['Ga'],R['He']); H=R['He'][35:,35:]; psi=(st[1]-st[2])/(.5*float((H@H).sum())); s,_=wf.design(lam,N,ne,psi); S=wf.full(B,s); G=R['Ga'].clone(); l,V=torch.linalg.eigh((G+G.T)/2); G=(V*l.clamp(min=0))@V.T; lin=float((G*S).sum()); q=psi/2*float((s*s).sum()); return dict(R=root(S).float().to(D),S=S.float().to(D),G=(G/lin).float().to(D),rho=q/lin,H=R['He'].float().to(D),n=int((s>0).sum()))
if __name__=='__main__':
    first,m,T=map(int,sys.argv[1:4]); out=sys.argv[4]; p,N=int(sys.argv[5]),int(sys.argv[6]); ne=max(2,round(N*9/40)); Q=fresh(first,m,T); W=len(range(0,T-1,20)); cap=int(os.environ.get('CAP',4096)); pr=prior(os.environ.get('PRI','c0.pt,c1.pt').split(','),N,ne); print('active directions',pr['n'],'noise ratio',round(pr['rho'],2)); k=max(1,min(m,cap//(W*N))); o=TTC(k*W*N); res={}; t0=time.time()
    for a in sys.argv[7:]:
        C=[]; Us=[]
        for s in range(0,m,k): y=Q[s:s+k]; n=len(y); y=torch.cat((y,y[:1].expand(k-n,-1,-1))); c,u=srch(o,y,p,N,a,ne,pr,seed=s); C.append(c[:,:n]); Us.append(u[:n].cpu())
        C=torch.cat(C,1); res[a]=dict(C=C,U=torch.cat(Us)); torch.save(res,out+'.pt'); print(f'{a:16s} N {N} rms of the mean '+' '.join(f'{x:.2f}' for x in (C.mean((1,2)).sqrt()*100).tolist())+' | median window '+' '.join(f'{x:.2f}' for x in (C.flatten(1).median(1).values.sqrt()*100).tolist())+f'  s {time.time()-t0:.0f}',flush=True)
    print('JOB_OK')
