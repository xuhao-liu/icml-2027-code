"""where does the mean cost of a random edit come from? held-out training windows. usage: cross.py rd_dir net"""
import os,sys,glob; sys.path[:0]=['/data/private/user8/opensource/icml_exec_rate/pilot20']; import torch,numpy as np
from rn import loadnet
D='cuda:0'; M=loadnet(sys.argv[2]); T=[]
for f in sorted(glob.glob(sys.argv[1]+'/*.pt')):
    z=torch.load(f); ok=torch.nonzero(((z[3]//100)%20==7)&(z[3]%100==0))[:,0]
    for i in ok.split(256):
        A=M(z[0][i].to(D)).detach()/30; x,e=z[1][i].to(D).float()[:,1:],z[2][i].to(D).float()/30; e0=e[:,:1]; e=e[:,1:]; s=x@A; r=e-e0-s; T.append(torch.stack((x.square().sum(2).mean(1),e0.square().sum(2)[:,0],e.square().sum(2).mean(1),s.square().sum(2).mean(1),r.square().sum(2).mean(1),2*(e0*s).sum(2).mean(1),2*(e0*r).sum(2).mean(1),2*(s*r).sum(2).mean(1),r.mean(1).square().sum(1)),1).cpu())
T=torch.cat(T); print('unedited held-out windows',len(T)); print('|x|^2 | start, mean cost of an edited run | signal, noise, 2 e0.signal, 2 e0.noise, 2 signal.noise, squared mean of the noise (cm^2)')
for lo,hi in ((9,20),(20,40),(40,80),(80,150)):
    j=(T[:,0]>=lo)&(T[:,0]<hi); m=T[j].mean(0); print(f'{m[0]:.1f} | {1e4*m[1]:.1f} {1e4*m[2]:.1f} | '+' '.join(f'{1e4*v:.2f}' for v in m[3:].tolist())+f' | shrink of the start error {-float(m[6]/2/m[1]):.3f}')
from scipy.optimize import curve_fit
o=T[:,0].argsort(); bins=o.chunk(8); k=np.array([float(T[b,0].mean()) for b in bins]); y=np.array([-float(T[b,6].mean()/2/T[b,1].mean()) for b in bins]); f=lambda u,a,b:a*u/(b+u); (a,b),_=curve_fit(f,k,y,p0=(.09,38.),bounds=([0,1],[1,1000])); phi=float((T[:,8]-(T[:,6]/2).square()/T[:,1]).sum()/(T[:,4]).sum()); phi=phi-(1-phi)/39 # the mean of 39 independent draws still holds 1/39 of the independent part
print('shrink a,b',a,b,'values',[round(v,3) for v in y],'common share of the noise',round(phi,3)); torch.save(dict(a=float(a),b=float(b),phi=phi),sys.argv[3])
