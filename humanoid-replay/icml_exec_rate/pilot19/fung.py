"""is the progress of the search summarized by one number, the chance that a draw of the current proposal meets a fixed target? (design)
usage: fung.py first m T out passes arm ...
arms: q0[:N]            plain search
      re:k              restart from the proposal of plain search after k passes (mean and spread), start states settled anew
      al:a:k            mean = a times an independent solution (another seed, 8 passes), spread as plain search has after k passes on average
      net:file:k        mean from a network, spread as above"""
import os,sys,json,time; sys.path[:0]=['/data/private/user8/opensource/icml_exec_rate/pilot10']; from p10 import *
def search(o,Q,p,N,ne=9,H=40,E_=20,U0=None,sd0=None,warm=4,seed=0):
    m,T,_=Q.shape; o.g.manual_seed(seed); st=torch.arange(0,T-1,E_,device=D); W=len(st); assert o.n==m*W*N; G=T//KN+1+(H+LA)//KN+2; k=H//KN+1; ke=E_//KN
    def pad(x,f): 
        if x is None: return f.clone()
        x=x[:,:G]; return torch.cat((x,f[:,x.shape[1]:]),1).clone()
    U=pad(U0,torch.zeros(m,G,35,device=D)); sd=pad(sd0,SC_.expand(m,G,35)); mid=torch.arange(m,device=D).repeat_interleave(W*N); w=torch.arange(m*W,device=D); t0=st.repeat(m); mw=torch.arange(m,device=D).repeat_interleave(W); kn=(t0//KN)[:,None]+torch.arange(k,device=D); T0=t0.repeat_interleave(N); S=None; first=(T0==0); left=torch.where(t0==0,w+W-1,w-1).repeat_interleave(N)*N; C=[];P=[]
    for it in range(-warm,p+1):
        mu=U[mw[:,None],kn]; s_=sd[mw[:,None],kn].clone(); s_[t0>0,0]=0.; V=mu[:,None]+s_[:,None]*torch.randn(m*W,N,k,35,device=D,generator=o.g); V[:,0]=mu; F_=V.flatten(0,1); cmd,ref=o.window(Q,mid,T0,H+LA,torch.cat((F_,F_[:,-1:]),1))
        if S is not None: S['qp']=S['qp'].clone(); S['qp'][left,:2]=ref[:,0,:2]
        c,S,_=o.run(cmd,ref,H,S,left if S is not None else None,None if S is None else first,keep=E_)
        if it<0: continue
        C.append(c.view(m,W,N,H).mean(3)); P.append((U.clone(),sd.clone()))
        if it==p: break
        j=J(c,F_,E_).view(m*W,N); a,b=cem(j,V,ne); own=kn[:,1:ke+1]; U[mw[:,None],own]=a[:,1:ke+1]; sd[mw[:,None],own]=torch.maximum(b[:,1:ke+1],.1*SC_); z=t0==0; U[mw[z],0]=a[z,0]; sd[mw[z],0]=torch.maximum(b[z,0],.1*SC_)
    return torch.stack(C),P # costs [p+1,m,W,N], candidate 0 is the mean
if __name__=='__main__':
    first,m,T=map(int,sys.argv[1:4]); out=sys.argv[4]; p=int(sys.argv[5]); Q=fresh(first,m,T); m=len(Q); W=len(range(0,T-1,20)); cap=int(os.environ.get('CAP',4096)); t0=time.time(); res={}
    def go(N,U0=None,sd0=None,seed=0,p=p):
        k=max(1,min(m,cap//(W*N))); o=TTC(k*W*N); C=[];P=[]
        for s in range(0,m,k):
            f=lambda x:None if x is None else torch.cat((x[s:s+k],x[:1].expand(k-len(x[s:s+k]),*x.shape[1:]))); y=f(Q); n=len(Q[s:s+k]); c,q=search(o,y,p,N,U0=f(U0),sd0=f(sd0),seed=seed+s); C.append(c[:,:n].cpu()); P.append([(a[:n],b[:n]) for a,b in q])
        del o; torch.cuda.empty_cache(); return torch.cat(C,1),[tuple(torch.cat([x[i][j] for x in P]) for j in (0,1)) for i in range(p+1)]
    CA,PA=go(40,seed=100,p=8); C0,P0=go(40,seed=0,p=8); prof=[x[1].mean((0,1),keepdim=True).expand_as(x[1]) for x in P0]; torch.save(dict(CA=CA,UA=PA[-1][0].cpu(),prof=[(x[0,0]/SC_).cpu() for x in prof]),out+'_ref.pt'); print('spread of the proposal by pass (mean ratio to the start)',' '.join(f'{float((x[0,0]/SC_).mean()):.2f}' for x in prof),f's {time.time()-t0:.0f}',flush=True)
    def show(nm,C): res[nm]=C; torch.save(res,out+'.pt'); r=(C[:,:,:,0].mean((1,2)).sqrt()*100).tolist(); hit=[float((C[i]<=CA[8,:,:,:1]).float().mean()) for i in range(len(C))]; print(f'{nm:16s} rms of the mean '+' '.join(f'{x:.2f}' for x in r)+' | share of draws at or below the 8-pass cost of the other seed '+' '.join(f'{x:.3f}' for x in hit)+f'  s {time.time()-t0:.0f}',flush=True)
    show('seedA',CA); show('q0',C0)
    for a in sys.argv[6:]:
        x=a.split(':')
        if x[0]=='q0': C,_=go(int(x[1]))
        elif x[0]=='re': C,_=go(40,*P0[int(x[1])],seed=7)
        elif x[0]=='al': C,_=go(40,float(x[1])*PA[-1][0],prof[int(x[2])],seed=11)
        elif x[0]=='net':
            sys.path.insert(0,'.'); import net as NN; z=torch.load(x[1]); M=NN.Net().to(D); M.load_state_dict(z['net']); M.eval(); K=T//KN+1; mu,_=M(NN.tokens(Q,K)); C,_=go(40,NN.decode(mu,Q).detach(),prof[int(x[2])],seed=13)
        elif x[0]=='lin':
            import ridge; C,_=go(40,ridge.predict(torch.load(x[1]),Q,float(x[3])),prof[int(x[2])],seed=13)
        show(a,C)
    print('JOB_OK')
