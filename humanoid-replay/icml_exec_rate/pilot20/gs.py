"""search by Gauss-Newton steps on the error trajectory. usage: gs.py first m T out passes arm ...
 gz:lam[:step]                 no draws: one run of the current command per window, pooled response A
 gn:lam:N:a:rho[:step]         N draws with spread a around the command; the window's own response = A + ridge fit of the remainder (rho); rho=0 -> no pooled response (window only, ridge 30)
 el:N                          elites (present method)
after every update start states are refreshed REF times (single worlds). reported: rms window cost with settled start states"""
import os; from gn import *; from sh2 import sub
def srch3(os_,Q,p,arm,A,warm=6,seed=0,REF=4):
    x=arm.split(':'); N={'gz':1,'gn':int(x[2]) if x[0]=='gn' else 0,'el':int(x[1]) if x[0]=='el' else 0}[x[0]]; w1=Win(os_[1],Q,1); w=Win(os_[N],Q,N) if N>1 else w1; g=torch.Generator(device=D).manual_seed(seed); U=torch.zeros(w.m,w.G,35,device=D); n=w.m*w.W; ar=torch.arange(n,device=D); z1=torch.zeros(n,1,w.k,35,device=D); sd=torch.ones(w.m,w.G,35,device=D); C=[]; ne=max(2,round(N*9/40))
    def settle(S,k):
        w1.S=S
        for _ in range(k): w1.run(U,z1)
        return w1.S
    S=settle(None,warm)
    for it in range(p+1):
        S8=settle(S,8); w1.S=S8; C.append(w1.run(U,z1).mean(-1)[:,0].view(w.m,w.W).cpu())
        if it==p: break
        S=S8 if it==0 else settle(S,REF); w.S=S if N==1 else sub(S,ar.repeat_interleave(N))
        if x[0]=='el':
            z=torch.randn(n,N,w.k,35,device=D,generator=g)*w.free[:,None]*sd[w.mw[:,None],w.kn][:,None]; z[:,0]=0.; c=w.run(U,z*SC_); i=score_cost(c).topk(ne,1,largest=False).indices; v=z[ar[:,None],i]; s_=v.std(1,unbiased=False); t=sd.clone(); ow=w.kn[:,1:w.ke+1]; t[w.mw[:,None],ow]=s_[:,1:w.ke+1].clamp(min=.1); sd=t; st=v.mean(1); dU=st*SC_
        else:
            lam=float(x[1])*1e-4; z=torch.randn(n,N,w.k,35,device=D,generator=g)*w.free[:,None]*(float(x[3]) if N>1 else 0.); z[:,0]=0.; c,E=runx(w,U,rotxy(z,w.h,True)*SC_); E=E*WV.sqrt(); e0=E[:,0]; P=A[None]
            if N>1:
                X=z.flatten(2)[:,1:,35:]; Y=E[:,1:]-e0[:,None]; rho=float(x[4]); P=A[None]*(rho>0); rr=rho if rho>0 else 30.; a2=float(x[3])**2; R=Y-X@P; dA=X.transpose(1,2)@torch.linalg.solve(X@X.transpose(1,2)+rr*a2*torch.eye(N-1,device=D),R); P=P+dA
            Hm=P@P.transpose(1,2)+lam*torch.eye(140,device=D); q=(P@e0[:,:,None])[:,:,0]; st=-torch.linalg.solve(Hm.expand(n,-1,-1),q[:,:,None])[:,:,0]; f=float(x[5]) if N>1 and len(x)>5 else float(x[2]) if N==1 and len(x)>2 else 1.; st=torch.cat((torch.zeros(n,35,device=D),f*st),1).view(n,1,w.k,35); dU=rotxy(st,w.h,True)[:,0]*SC_
        S=sub(w.S,ar*N) if N>1 else w.S; U=w.own(U,U[w.mw[:,None],w.kn]+dU)
    return torch.stack(C),U
if __name__=='__main__':
    first,m,T=map(int,sys.argv[1:4]); out=sys.argv[4]; p=int(sys.argv[5]); Q=fresh(first,m,T); W=len(range(0,T-1,20)); cap=int(os.environ.get('CAP',4096)); A=torch.load(os.environ.get('RESP','a0.pt'))['A'].to(D); res={}; t0=time.time()
    for a in sys.argv[6:]:
        x=a.split(':'); N={'gz':1,'gn':int(x[2]) if x[0]=='gn' else 0,'el':int(x[1]) if x[0]=='el' else 0}[x[0]]; k=max(1,min(m,cap//(W*N))); oo={1:TTC(k*W)}; 
        if N>1: oo[N]=TTC(k*W*N)
        C=[]; Us=[]
        for s in range(0,m,k): y=Q[s:s+k]; n=len(y); y=torch.cat((y,y[:1].expand(k-n,-1,-1))); c,u=srch3(oo,y,p,a,A,seed=s); C.append(c[:,:n]); Us.append(u[:n].cpu())
        del oo; torch.cuda.empty_cache(); C=torch.cat(C,1); res[a]=dict(C=C,U=torch.cat(Us)); torch.save(res,out+'.pt'); print(f'{a:20s} settled rms '+' '.join(f'{x:.2f}' for x in (C.mean((1,2)).sqrt()*100).tolist())+' | median window '+' '.join(f'{x:.2f}' for x in (C.flatten(1).median(1).values.sqrt()*100).tolist())+f'  s {time.time()-t0:.0f}',flush=True)
    print('JOB_OK')
