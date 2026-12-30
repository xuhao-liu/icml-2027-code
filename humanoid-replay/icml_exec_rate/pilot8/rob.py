"""receding-horizon command optimization with M particles per candidate (PROTOCOL.md). usage: rob.py first m T out I,N,M,H,E,mean ..."""
import sys,json,time; sys.path.insert(0,'/data/private/user8/opensource/icml_exec_rate/pilot7'); from ttc4 import *
def opt(o,Q,I,N,M,H,E_,mean,noise=1e-3,reset=False):
    """worlds are ordered motion, candidate, particle. particles share the command and differ only by start noise (particle 0 has none when M=1)"""
    m,T,_=Q.shape; n=m*N*M; assert o.n==n; G=T//KN+1+(H+LA)//KN+2; U=torch.zeros(m,G,35,device=D); mid=torch.arange(m,device=D).repeat_interleave(N*M); k=H//KN+1; S=None; zero=torch.zeros(n,dtype=torch.long,device=D); no=torch.zeros(n,dtype=torch.bool,device=D); ar=torch.arange(m,device=D); pt=torch.arange(M,device=D).repeat(m*N); src=mid*M+pt; on=[]
    z0=noise*torch.randn(m*M,29,device=D,generator=o.g) if M>1 else None
    def pick(K,X,i): w=((ar*N+i)[:,None]*M+torch.arange(M,device=D)).flatten(); return dict(qp=K['qp'][w],qv=K['qv'][w],wsa=K['wsa'][w],last=K['last'][w],X=X[w,:E_],C={a:x[w] for a,x in K['C'].items()})
    def mix(g,a,b): g=g.repeat_interleave(M); f=lambda x,y:torch.where(g.view(-1,*[1]*(x.dim()-1)),x,y); return {z:(f(a[z],b[z]) if z!='C' else {y:f(a['C'][y],b['C'][y]) for y in a['C']}) for z in a}
    for t0 in range(0,T-1,E_):
        b=t0//KN; mu=U[:,b:b+k].clone(); sd=SC_.expand(m,k,35).clone(); best=torch.full((m,),9e9,device=D); Bu=mu.clone(); BS=None
        if t0: sd[:,:2]=0.
        def sim(V,H_):
            F_=V.flatten(0,1).repeat_interleave(M,0); cmd,ref=o.window(Q,mid,zero+t0,H+LA,torch.cat((F_,F_[:,-1:]),1))
            if S is None: # first window: the reference start, plus the particle's own noise
                r=ref[:,0].clone(); v=torch.cat(((ref[:,1,:3]-ref[:,0,:3])*50,torch.zeros(n,3,device=D),(ref[:,1,7:]-ref[:,0,7:])*50),1)
                if M>1: r[:,7:]+=z0[src]
                C={a:torch.zeros_like(x) for a,x in o.e.C.items()}; return o.run(cmd,ref,H_,dict(qp=r,qv=v,wsa=torch.zeros_like(o.e.wsa),last=torch.zeros(n,29,device=D),C=C),torch.arange(n,device=D),no,keep=E_)
            return o.run(cmd,ref,H_,S,src,no,keep=E_)
        for it in range(I):
            V=mu[:,None]+sd[:,None]*torch.randn(m,N,k,35,device=D,generator=o.g); V[:,0]=mu; c,K,X=sim(V,H); j=(J(c,V.flatten(0,1).repeat_interleave(M,0),E_)).view(m,N,M).mean(2); v,i=j.min(1); g=v<best; best=torch.where(g,v,best); Bu=torch.where(g[:,None,None],V[ar,i],Bu); new=pick(K,X,i); BS=new if BS is None else mix(g,new,BS); mu,sd=cem(j,V); sd=torch.maximum(sd,.1*SC_)
            if t0: sd[:,:2]=0.
        if mean: _,K,X=sim(mu[:,None].expand(-1,N,-1,-1),E_); Bu=mu; BS=pick(K,X,ar*0)
        U[:,b:b+k]=Bu; S={a:x for a,x in BS.items() if a!='X'}; X=BS['X']
        if reset and t0+E_<T: S['qp']=S['qp'].clone(); S['qp'][:,:2]=Q[:,t0+E_,:2].repeat_interleave(M,0)
        ix=(t0+1+torch.arange(E_,device=D)).clamp(max=T-1); rf=o.pts(Q[:,ix].reshape(-1,36)).view(m,1,E_,14,3); on.append((o.pts(X.reshape(-1,36)).view(m,M,E_,14,3)-rf).norm(dim=-1).mean((1,2,3)))
    return U,100*torch.stack(on,1).mean(1)
def rep(o,Q,U,R=32):
    """replay in R fresh worlds: error, bias part and spread part per motion (cm)"""
    m,T,_=Q.shape; assert o.n==m*R; mid=torch.arange(m,device=D).repeat_interleave(R); cmd,ref=o.window(Q,mid,torch.zeros_like(mid),T+LA,U[mid]); H=T-1; o.g.manual_seed(4321); _,_,X=o.run(cmd,ref,H,noise=1e-3); er=0;bi=0;sp=0;c=0; fall=(((X[:,:,2]-ref[:,1:H+1,2]).abs()>.25)|((q2m(X[:,:,3:7])[...,2,:]*q2m(ref[:,1:H+1,3:7])[...,2,:]).sum(-1)<np.cos(1.))).any(1)
    for t in range(0,H,4): d=(o.pts(X[:,t])-o.pts(ref[:,t+1])).view(m,R,14,3); mu=d.mean(1,keepdim=True); er=er+d.norm(dim=-1).mean((1,2)); bi=bi+mu.square().sum(-1).mean((1,2)); sp=sp+(d-mu).square().sum(-1).mean((1,2))*R/(R-1); c+=1
    return 100*er/c,100*(bi/c-sp/c/R).clamp(min=0).sqrt(),100*(sp/c).sqrt(),fall.float().view(m,R).mean(1)
if __name__=='__main__':
    import warp as wp
    first,m,T=map(int,sys.argv[1:4]); out=sys.argv[4]; Q=real(first+m,T)[first:]; m=len(Q); G=T//KN+8; t0=time.time(); print('clips',m,flush=True); RR=TTC(m*32); RC=TTC(m*32); W_=RC.e.wm; f=wp.to_torch(W_.geom_friction); f*=.8; b=wp.to_torch(W_.body_mass); import mujoco as mj; tid=mj.mj_name2id(mj.MjModel.from_xml_path(E.XML),mj.mjtObj.mjOBJ_BODY,'torso_link'); b[...,tid]+=1.; print('changed physics: friction x .8, torso mass now',float(b.flatten()[tid]),flush=True); res={}
    def show(nm,U,on,st):
        U=torch.nn.functional.pad(U,(0,0,0,max(0,G-U.shape[1]))); a=rep(RR,Q,U); c=rep(RC,Q,U); ix=[torch.randint(m,(m,),device=D) for _ in range(500)]; bt=torch.stack([a[0][i].mean() for i in ix]); res[nm]=dict(err=a[0].cpu().tolist(),bias=a[1].cpu().tolist(),spread=a[2].cpu().tolist(),fall=a[3].cpu().tolist(),err_changed=c[0].cpu().tolist(),fall_changed=c[3].cpu().tolist(),online=on,steps=st); print(f'{nm:26s} online {np.mean(on):5.2f} | replay {float(a[0].mean()):5.2f} cm [{float(bt.quantile(.025)):.2f},{float(bt.quantile(.975)):.2f}] bias {float(a[1].mean()):5.2f} spread {float(a[2].mean()):5.2f} falls {100*float(a[3].mean()):.1f}% | changed physics {float(c[0].mean()):5.2f} falls {100*float(c[3].mean()):.1f}% | depth {st}  s {time.time()-t0:.0f}',flush=True); json.dump(res,open(out+'.json','w')); torch.save(U.cpu(),out+'_'+nm.replace(' ','')+'.pt')
    show('nominal',torch.zeros(m,G,35,device=D),[float('nan')],0)
    for a in sys.argv[5:]:
        I,N,M,H,E_,mean=map(int,a.split(',')); k=max(1,min(m,4096//(N*M))); o=TTC(k*N*M); O=[];ON=[]
        for s in range(0,m,k): x=Q[s:s+k]; c=len(x); x=torch.cat((x,x[:1].expand(k-c,-1,-1))); u,on=opt(o,x,I,N,M,H,E_,mean); O.append(u[:c]); ON+=on[:c].cpu().tolist(); torch.cuda.empty_cache()
        show(f'I{I} N{N} M{M} H{H} E{E_} {"mean" if mean else "best"}',torch.cat(O),ON,len(range(0,T-1,E_))*(I*H+(E_ if mean else 0))); del o; torch.cuda.empty_cache()
    print('JOB_OK')