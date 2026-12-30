"""online position fixes with a counted number of bits (PROTOCOL.md)
usage: rate.py first m T out cmd.pt|none,... delta_cm,... [every] [gain]     every = correction interval in 0.2 s blocks; delta 0 = exact fixes, -1 = no fixes"""
import sys,json,time; sys.path[:0]=['/data/private/user8/opensource/icml_exec_rate/pilot10','/data/private/user8/opensource/icml_exec_rate/pilot8','/data/private/user8/opensource/icml_exec_rate/pilot7']; from p10 import *
def online(o,Q,U,dl,every=5,g=1.,R=8,noise=1e-3,seed=4321):
    """R copies per clip; every copy gets its own fixes: index = round(position error still to be corrected / dl), the command is shifted by gain * index * dl on knots the policy has not read yet
    returns root xy error [n,T-1,2], local error, falls, indices [n,fixes,2]"""
    m,T,_=Q.shape; assert o.n==m*R; mid=torch.arange(m,device=D).repeat_interleave(R); n=m*R; G=T//KN+6; UL=torch.nn.functional.pad(U,(0,0,0,max(0,G-U.shape[1])))[mid].clone(); off=torch.zeros(n,G+4,2,device=D); z=torch.zeros(n,dtype=torch.long,device=D); S=None; ids=torch.arange(n,device=D); o.g.manual_seed(seed); I=[];E_=[];lo=0;fa=torch.zeros(n,dtype=torch.bool,device=D);c_=0
    for t0 in range(0,T-1,KN):
        b=t0//KN; cmd,ref=o.window(Q,mid,z+t0,KN+LA,UL[:,b:b+3]); _,S,X=o.run(cmd,ref,KN,S,None if S is None else ids,None if S is None else z.bool(),keep=KN,noise=noise if S is None else 0.)
        rf=ref[:,1:KN+1]; E_.append(X[...,:2]-rf[...,:2]); p,r=o.pts(X.reshape(-1,36)).view(n,KN,14,3),o.pts(rf.reshape(-1,36)).view(n,KN,14,3); lo=lo+((p-X[:,:,None,:3]*o.xy)-(r-rf[:,:,None,:3]*o.xy)).norm(dim=-1).mean((1,2)); c_+=1; fa|=(((X[...,2]-rf[...,2]).abs()>.25)|((q2m(X[...,3:7])[...,2,:]*q2m(rf[...,3:7])[...,2,:]).sum(-1)<np.cos(1.))).any(1); b+=1
        if dl>=0 and b%every==0 and t0+KN<T-1:
            d=X[:,-1,:2]-ref[:,KN,:2]; e=d+off[:,-1]-off[:,b]; k=torch.round(e/dl) if dl>0 else e; I.append(k); c=(-g*k*(dl if dl>0 else 1.)).clamp(-.5,.5)
            for j in range(b+2,off.shape[1]): f=min(1.,(j-b-1)/2); off[:,j]+=f*c; UL[:,min(j,UL.shape[1]-1),:2]+=f*c if j<UL.shape[1] else 0.
    return torch.cat(E_,1),100*lo/c_,fa.float(),torch.stack(I,1) if I else None
def entropy(I): _,c=I.long().flatten().unique(return_counts=True); p=c/c.sum(); return float(-(p*p.log2()).sum())
if __name__=='__main__':
    first,m,T=map(int,sys.argv[1:4]); out=sys.argv[4]; every=int(sys.argv[7]) if len(sys.argv)>7 else 5; g=float(sys.argv[8]) if len(sys.argv)>8 else 1.; Q=fresh(first,m,T); m=len(Q); o=TTC(m*8); o.xy=torch.tensor([1.,1.,0.],device=D); res={}; t0=time.time()
    for c in sys.argv[5].split(','):
        U=torch.zeros(m,T//KN+6,35,device=D) if c=='none' else torch.load(c).to(D)[:m]
        for dl in map(float,sys.argv[6].split(',')):
            e,l,f,I=online(o,Q,U,dl/100,every,g); e=e*100; h=entropy(I) if dl>0 else float('nan'); ms=e.square().mean(1); L_=[10,50,100,200,400]; inc=[float((e[:,L:]-e[:,:-L]).square().mean()) for L in L_]; mu=e.view(m,8,-1,2); sp=[float(((mu-mu.mean(1,keepdim=True))[:,:,L:]-(mu-mu.mean(1,keepdim=True))[:,:,:-L]).square().mean()*8/7) for L in L_]
            nm=f'{c.split("/")[-1][:-3] if c!="none" else "none"}|{dl:g}'; res[nm]=dict(ms=ms.view(m,8,2).mean(1).cpu().tolist(),H=h,Hclip=[entropy(I.view(m,8,-1,2)[i]) for i in range(m)] if dl>0 else None,inc=inc,spread=sp,lags=L_,loc=l.view(m,8).mean(1).cpu().tolist(),fall=f.view(m,8).mean(1).cpu().tolist()); json.dump(res,open(out+'.json','w'))
            print(f'{nm:34s} rms xy {float(ms.mean().sqrt()):6.2f} cm | bits/axis/fix {h:.2f} = {h/every*5:.2f} bit/s | rms move over 0.2,1,2,4,8 s '+' '.join(f'{x**.5:.1f}' for x in inc)+' | around the mean '+' '.join(f'{x**.5:.1f}' for x in sp)+f' | local {float(l.mean()):.2f} falls {100*float(f.mean()):.1f}%  s {time.time()-t0:.0f}',flush=True)
    print('JOB_OK')