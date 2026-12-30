"""as sh.py, plus start states refreshed between passes by a few single-world runs of the current command. arm syntax  name@k  (k refresh passes of 20 steps, default 0)
reported: rms window cost of the command after each update, with fully settled start states (8 refresh passes), so all arms are measured the same way
 diag:a | wf:a[:d] | bay:a:r[:d] | wfs:a = designed shape, overall spread re-estimated from the elites | tr:a:r[:d] = default spread, Bayes gradient"""
import os; from sh import *; import sh
def sub(S,i): return {k:(v[i] if k!='C' else {a:b[i] for a,b in v.items()}) for k,v in S.items()}
def srch2(o,o1,Q,p,N,arm,ne,pr,warm=6,seed=0,H=40):
    arm,_,r=arm.partition('@'); ref=int(r or 0); x=arm.split(':'); w=Win(o,Q,N,H=H); w1=Win(o1,Q,1,H=H); o.g.manual_seed(seed); U=torch.zeros(w.m,w.G,35,device=D); n=w.m*w.W; ar=torch.arange(n,device=D); z1=torch.zeros(n,1,w.k,35,device=D); sd=torch.ones(w.m,w.G,35,device=D); al=float(x[1]); q={'wf':2,'bay':3,'tr':3}.get(x[0],9); dec=float(x[q]) if len(x)>q else 1.; sh_=x[0] in ('wf','bay','wfs'); C=[]; sc=torch.ones(n,device=D)
    def settle(S,k): 
        w1.S=S
        for _ in range(k): w1.run(U,z1)
        return w1.S
    S=settle(None,warm); bg=dict(R=torch.eye(175,device=D),S=torch.eye(175,device=D),G=pr['G0'],rho=pr['rho0']) if x[0]=='tr' else pr
    for it in range(p+1):
        S8=settle(S,8); w1.S=S8; C.append(w1.run(U,z1).mean(-1)[:,0].view(w.m,w.W).cpu()); 
        if it==p: break
        if ref or it==0: S=settle(S,max(ref,1)) if it else S8
        w.S=sub(S,ar.repeat_interleave(N))
        if x[0]=='diag': z=torch.randn(n,N,w.k,35,device=D,generator=o.g)*w.free[:,None]*al*sd[w.mw[:,None],w.kn][:,None]
        elif x[0]=='tr': z=torch.randn(n,N,w.k,35,device=D,generator=o.g)*w.free[:,None]*al*dec**it
        else: z=(torch.randn(n,N,175,device=D,generator=o.g)@pr['R'].T).view(n,N,w.k,35)*al*dec**it*(sc[:,None,None,None] if x[0]=='wfs' else 1.)
        z[:,0]=0.; hd=sh_ or x[0]=='tr'; c=w.run(U,(rotxy(z,w.h,True) if hd else z)*SC_); S=sub(w.S,ar*N); y=score_cost(c)
        if x[0] in ('diag','wf','wfs'):
            i=y.topk(ne,1,largest=False).indices; v=z[ar[:,None],i]; st=v.mean(1)
            if x[0]=='diag': s_=v.std(1,unbiased=False)/al; t=sd.clone(); ow=w.kn[:,1:w.ke+1]; t[w.mw[:,None],ow]=s_[:,1:w.ke+1].clamp(min=.1); sd=t
            if x[0]=='wfs': sc=(sc*(v.var(1,unbiased=False).sum((1,2))/z.var(1).sum((1,2))).sqrt()).clamp(min=.1)
        else:
            X=z.flatten(2); X=X-X.mean(1,keepdim=True); yc=y-y.mean(1,keepdim=True); K=X@bg['G']@X.transpose(1,2); tr=K.diagonal(dim1=1,dim2=2).mean(1); K=K+(tr*bg['rho'])[:,None,None]*torch.eye(N,device=D); g=((torch.linalg.solve(K,yc[:,:,None])[:,:,0][:,None]@X)[:,0])@bg['G']; u=g@bg['S']*(al*dec**it)**2; st=(-float(x[2])*u/(g*u).sum(1,keepdim=True).clamp(min=1e-20).sqrt()).view(n,w.k,35)
        new=U[w.mw[:,None],w.kn]+(rotxy(st[:,None],w.h,True)[:,0] if hd else st)*SC_; U=w.own(U,new)
    return torch.stack(C),U
if __name__=='__main__':
    first,m,T=map(int,sys.argv[1:4]); out=sys.argv[4]; p,N=int(sys.argv[5]),int(sys.argv[6]); ne=max(2,round(N*9/40)); Q=fresh(first,m,T); W=len(range(0,T-1,20)); cap=int(os.environ.get('CAP',4096)); pf=os.environ.get('PRI','c0.pt,c1.pt').split(','); pr=prior(pf,N,ne); R,st=wf.load(pf); G=R['Ga']; l,V=torch.linalg.eigh((G+G.T)/2); G=(V*l.clamp(min=0))@V.T; pr['G0']=(G/G.trace()).float().to(D); pr['rho0']=float(st[1]/st[2]-1); k=max(1,min(m,cap//(W*N))); o=TTC(k*W*N); o1=TTC(k*W); res={}; t0=time.time()
    for a in sys.argv[7:]:
        C=[]; Us=[]
        for s in range(0,m,k): y=Q[s:s+k]; n=len(y); y=torch.cat((y,y[:1].expand(k-n,-1,-1))); c,u=srch2(o,o1,y,p,N,a,ne,pr,seed=s); C.append(c[:,:n]); Us.append(u[:n].cpu())
        C=torch.cat(C,1); res[a]=dict(C=C,U=torch.cat(Us)); torch.save(res,out+'.pt'); print(f'{a:16s} N {N} settled rms '+' '.join(f'{x:.2f}' for x in (C.mean((1,2)).sqrt()*100).tolist())+' | median window '+' '.join(f'{x:.2f}' for x in (C.flatten(1).median(1).values.sqrt()*100).tolist())+f'  s {time.time()-t0:.0f}',flush=True)
    print('JOB_OK')
