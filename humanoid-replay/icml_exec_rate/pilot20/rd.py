"""how far, and with how many bits, must a window's command move? held-out windows of unedited motions, response from rj2.pt. usage: rd.py"""
import glob,torch,numpy as np
from rj_net import loadnet
D='cuda:0'; M=loadnet('rj2.pt'); c,e=[],[]
for f in sorted(glob.glob('jd/*.pt')):
    z=torch.load(f); b=z[3]//100; r=z[3]%100; ok=(b%20==7)&(r==0); c.append(z[0][ok]); e.append(z[2][ok][:,0].float()/30)
c,e=torch.cat(c).to(D),torch.cat(e).to(D); print('windows',len(c),'start cost cm^2',float(e.square().sum(1).mean())*1e4)
with torch.no_grad(): A=torch.cat([M(x)/30 for x in c.split(256)])
for nm,ix in (('own knots b+1..b+4',slice(3*35,7*35)),('all 8 knots',slice(0,280))):
    B=A[:,ix]; H=B@B.transpose(1,2); g=(B@e[:,:,None]); I=torch.eye(H.shape[1],device=D); print(nm,'  damping 1e-4 m^2 | predicted cost cm^2 | mean |x|, rms |x| | mean |x|^2/(2 ln2) bits'); Y=None
    for l in (1000,300,100,30,10,3,1):
        x=-torch.linalg.solve(H+l*1e-4*I,g); y=(x.transpose(1,2)@B)[:,0]; n=x[:,:,0].norm(dim=1); print(f'  {l:5d}  {float((e+y).square().sum(1).mean())*1e4:7.1f}   {float(n.mean()):.2f} {float(n.square().mean())**.5:.2f}   {float(n.square().mean())/2/np.log(2):.1f}')
        if l==10: Y=y
    # rate-distortion of the correction itself (as a vector in error space), Gaussian with the measured covariance; scale per window removed
    for nm2,s in (('raw',torch.ones(len(Y),device=D)),('per-window scale known',Y.square().sum(1).sqrt())):
        Z=Y/s[:,None]; mu=torch.linalg.eigvalsh(Z.T@Z/len(Z)).flip(0).clamp(min=0); tot=mu.sum(); out=[]
        for fr in (.7,.5,.3,.2,.1):
            lo,hi=0.,float(mu.max())
            for _ in range(60):
                w=(lo+hi)/2; lo,hi=(w,hi) if float(mu.clamp(max=w).sum())<fr*float(tot) else (lo,w)
            out.append(f'{fr}:{float(.5*torch.log2((mu/w).clamp(min=1)).sum()):.1f}')
        print('   bits to leave a share of the correction energy,',nm2,' '.join(out),'| effective dimension',round(float(tot**2/mu.square().sum()),1))
