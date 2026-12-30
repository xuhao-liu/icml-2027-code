"""Gauss-Newton steps from the pooled response with a ladder of damping values; every pass tries the ladder and keeps the best step per window.
usage: ls.py first m T out passes arm ...     arm = ls:J:r[:sr]  J damping values (geometric from 3e-1 down to 1e-4 m^2), r extra random draws of spread sr (default .5) around the middle step
        rs:N:sr  the same selection rule with random draws only (control: no response)
reported: rms window cost with settled start states after every update"""
import os; from gn import *; from sh2 import sub
def ladder(J): return torch.logspace(np.log10(float(os.environ.get('LHI','1e-1'))),np.log10(float(os.environ.get('LLO','3e-4'))),J,device=D)
class Step:
    def __init__(s,A,J): s.ld=ladder(J); s.K=torch.stack([-torch.linalg.solve(A@A.T+l*torch.eye(140,device=D),A) for l in s.ld]) # [J,140,420]
    def __call__(s,e,h,k):
        """e [n,420] weighted error -> offsets [n,J,k,35] in the heading frame"""
        st=torch.einsum('jab,nb->nja',s.K,e); return torch.cat((torch.zeros(len(e),len(s.ld),35,device=D),st),2).view(len(e),len(s.ld),k,35)
def srch4(o,o1,Q,p,arm,A,warm=6,seed=0,REF=0,ev=True):
    x=arm.split(':'); J_,r_,sr=(int(x[1]),int(x[2]),float(x[3]) if len(x)>3 else .5) if x[0]=='ls' else (0,int(x[1])-1,float(x[2])); N=1+J_+r_; w1=Win(o1,Q,1); w=Win(o,Q,N); g=torch.Generator(device=D).manual_seed(seed); U=torch.zeros(w.m,w.G,35,device=D); n=w.m*w.W; ar=torch.arange(n,device=D); z1=torch.zeros(n,1,w.k,35,device=D); C=[]; stp=Step(A,J_) if J_ else None
    def settle(S,k,e=False):
        w1.S=S; q=None
        for _ in range(k): q=runx(w1,U,z1) if e else w1.run(U,z1)
        return (w1.S,q) if e else w1.S
    S=settle(None,warm); S,(c0,E0)=settle(S,1,True); e=E0[:,0]*WV.sqrt(); cnt=[]
    for it in range(p+1):
        if ev: w1.S=settle(S,8); C.append(w1.run(U,z1).mean(-1)[:,0].view(w.m,w.W).cpu())
        if it==p: break
        if REF: S=settle(S,REF)
        L=[torch.zeros(n,1,w.k,35,device=D)]
        if J_: L.append(stp(e,w.h,w.k))
        if r_: L.append((L[1][:,J_//2:J_//2+1] if J_ else L[0])+sr*torch.randn(n,r_,w.k,35,device=D,generator=g)*w.free[:,None])
        z=torch.cat(L,1); w.S=sub(S,ar.repeat_interleave(N)); c,E=runx(w,U,rotxy(z,w.h,True)*SC_); y=score_cost(c); i=y.argmin(1); cnt.append(i.cpu()); S=sub(w.S,ar*N+i); e=E[ar,i]*WV.sqrt(); U=w.own(U,U[w.mw[:,None],w.kn]+rotxy(z[ar,i][:,None],w.h,True)[:,0]*SC_)
    return (torch.stack(C) if ev else None),U,torch.stack(cnt)
if __name__=='__main__':
    first,m,T=map(int,sys.argv[1:4]); out=sys.argv[4]; p=int(sys.argv[5]); Q=fresh(first,m,T); W=len(range(0,T-1,20)); cap=int(os.environ.get('CAP',4096)); A=torch.load(os.environ.get('RESP','a0.pt'))['A'].to(D); res={}; t0=time.time()
    for a in sys.argv[6:]:
        b,_,rf=a.partition('@'); x=b.split(':'); N=1+int(x[1])+int(x[2]) if x[0]=='ls' else int(x[1]); k=max(1,min(m,cap//(W*N))); o,o1=TTC(k*W*N),TTC(k*W); C=[]; Us=[]; I=[]
        for s in range(0,m,k): y=Q[s:s+k]; n=len(y); y=torch.cat((y,y[:1].expand(k-n,-1,-1))); c,u,i=srch4(o,o1,y,p,b,A,seed=s,REF=int(rf or 0)); C.append(c[:,:n]); Us.append(u[:n].cpu()); I.append(i)
        del o,o1; torch.cuda.empty_cache(); C=torch.cat(C,1); I=torch.cat(I,1); res[a]=dict(C=C,U=torch.cat(Us)); torch.save(res,out+'.pt'); print(f'{a:16s} worlds per window {N:3d} settled rms '+' '.join(f'{x:.2f}' for x in (C.mean((1,2)).sqrt()*100).tolist())+' | median window '+' '.join(f'{x:.2f}' for x in (C.flatten(1).median(1).values.sqrt()*100).tolist())+' | choice share (0, ladder, random) '+' '.join(f'{x:.2f}' for x in [float((I==0).float().mean()),*[float((I==j).float().mean()) for j in range(1,1+(int(x[1]) if x[0]=='ls' else 0))],float((I>(int(x[1]) if x[0]=='ls' else 0)).float().mean())])+f'  s {time.time()-t0:.0f}',flush=True)
    print('JOB_OK')
