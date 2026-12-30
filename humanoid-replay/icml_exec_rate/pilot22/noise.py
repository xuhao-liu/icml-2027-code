"""channel noise: what the response network does not explain, against the size of the edit. held-out windows of ../pilot20/rd (own-knot edits, fixed start states). usage: noise.py net out"""
import os,sys,glob,torch,numpy as np; sys.path[:0]=['/data/private/user8/opensource/icml_exec_rate/pilot20']; from rn import loadnet
D='cuda:0'; os.chdir('/data/private/user8/opensource/icml_exec_rate/pilot22'); M=loadnet(sys.argv[1]); c,X,E,e0=[],[],[],[]
for f in sorted(glob.glob('../pilot20/rd/*.pt')):
    z=torch.load(f); ok=(z[3]//100)%20==7; c.append(z[0][ok]); X.append(z[1][ok]); E.append(z[2][ok])
c,X,E=[torch.cat(a) for a in (c,X,E)]; n2=[];r2=[];d2=[];sc=[]; Cw=0; mw=0; cnt=0; RS=[]
for i in torch.arange(len(c)).split(256):
    A=M(c[i].to(D))/30; x,e=X[i].to(D).float()[:,1:],E[i].to(D).float()/30; d=e[:,1:]-e[:,:1]; r=d-x@A; k=x.square().sum(2); n2.append(k.mean(1)); r2.append(r.square().sum(2).mean(1)); d2.append(d.square().sum(2).mean(1)); sc.append(e[:,0].square().sum(1)); q=r/k.sqrt()[:,:,None]; Cw=Cw+torch.einsum('wna,wnb->ab',q,q); mw=mw+q.sum((0,1)); cnt+=q.shape[0]*q.shape[1]
n2,r2,d2,sc=[torch.cat(a).detach().cpu() for a in (n2,r2,d2,sc)]; print('held-out windows',len(n2))
for lo,hi in ((9,20),(20,35),(35,60),(60,100),(100,150)):
    j=(n2>=lo)&(n2<hi); print(f'|x|^2 {lo}-{hi}: windows {int(j.sum())} |x|^2 {n2[j].mean():.1f} change {1e4*d2[j].mean():.1f} unexplained {1e4*r2[j].mean():.1f} cm^2, ratio to |x|^2 {1e4*(r2[j]/n2[j]).mean():.3f}, median {1e4*(r2[j]/n2[j]).median():.3f}')
a=np.polyfit(np.log(n2.numpy()),np.log(r2.numpy()),1); print('unexplained ~ |x|^2 ^',a[0]); q=torch.tensor([.1,.25,.5,.75,.9]); print('window spread of unexplained/|x|^2 cm^2',(1e4*(r2/n2)).quantile(q).tolist()); lg=torch.log(r2/n2); print('correlation of log noise with log start error',float(torch.corrcoef(torch.stack((lg,torch.log(sc+1e-5))))[0,1]))
Cw/=cnt; mw/=cnt; l=torch.linalg.eigvalsh(Cw).flip(0); print('noise spectrum share of first 1,2,4,8,16,32',[round(float(l[:k].sum()/l.sum()),2) for k in (1,2,4,8,16,32)],'mean part',float(mw.square().sum()/Cw.trace()))
torch.save(dict(Cw=Cw.cpu(),mw=mw.cpu(),ratio=(r2/n2),n2=n2,slope=a[0]),sys.argv[2])
