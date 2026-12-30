"""how linear is a window's error trajectory in its own command edit? own regression with many draws against the pooled response. usage: ceil.py spread motions"""
from gn import *
sp=float(sys.argv[1]); M=int(sys.argv[2]); O,_,zz=pool(); n=zz['n']; s0=np.cumsum(n)-n; q=zz['q']; O=O[::-1]; A=torch.load('a0.pt')['A'].to(D); o=TTC(20*200); o.g.manual_seed(5); R=[]
for b in range(M):
    i,j=O[5000+b]; Q=torch.tensor(q[s0[i]+j*400:s0[i]+(j+1)*400][None].astype('f')).to(D); w=Win(o,Q,200); U=torch.zeros(1,w.G,35,device=D); w.settle(U,3); XX=[];EE=[]; keep=w.S
    for r in range(6): z=sp*torch.randn(20,200,w.k,35,device=D,generator=o.g)*w.free[:,None]; w.S=keep; c,E=runx(w,U,rotxy(z,w.h,True)*SC_); XX.append(z.flatten(2)[...,35:]); EE.append(E*WV.sqrt())
    X,E=torch.cat(XX,1)[1:],torch.cat(EE,1)[1:]; tr,te=slice(0,1000),slice(1000,1200); mu=E[:,tr].mean(1,keepdim=True); X=X-X[:,tr].mean(1,keepdim=True); Y=E-mu; v=Y[:,te].square().sum((1,2)); o0=1-(Y[:,te]-X[:,te]@A).square().sum((1,2))/v; best=None
    for rho in (30.,100.,300.):
        G=X[:,tr].transpose(1,2)@X[:,tr]+rho*sp**2*torch.eye(140,device=D); a=torch.linalg.solve(G,X[:,tr].transpose(1,2)@Y[:,tr]); r2=1-(Y[:,te]-X[:,te]@a).square().sum((1,2))/v; best=r2 if best is None else torch.maximum(best,r2)
    R.append(torch.stack((o0,best,v/200*1e4),1).cpu())
R=torch.cat(R); print(f'spread {sp}: windows {len(R)}; explained share median: pooled {R[:,0].median():.2f}, own fit with 1000 draws {R[:,1].median():.2f}; quartiles own {R[:,1].quantile(.25):.2f} {R[:,1].quantile(.75):.2f}; energy weighted pooled {float((R[:,0]*R[:,2]).sum()/R[:,2].sum()):.2f} own {float((R[:,1]*R[:,2]).sum()/R[:,2].sum()):.2f}; variance cm^2 {R[:,2].mean():.1f}\nJOB_OK')
