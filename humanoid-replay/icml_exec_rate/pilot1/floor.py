"""how far does the executed motion move when the start state or the reference is changed by almost nothing? growth over time"""
import numpy as np,torch
from lib import *
D='cuda:0'; T=500; W=512; sim=Sim(1024); fk=sim.e.fk; q=windows('val.npz',W,T,21).to(D); W=len(q); g=torch.Generator(device=D).manual_seed(0); np.set_printoptions(precision=2,suppress=True,linewidth=200)
S=[0.,0.,1e-6,1e-5,1e-4,1e-3,1e-2,3e-2]
I=[]; 
for s in S: x=q.clone(); x[:,:,7:]+=s*torch.randn(W,1,29,device=D,generator=g); I.append(x)
ex=sim.run(q.repeat(len(S),1,1),torch.cat(I)); Y=body(ex,fk).view(len(S),W,T,14,3); r=body(q,fk); F=fell(ex,q.repeat(len(S),1,1)).view(len(S),W); ok=~F.any(0); print('windows',W,'no fall in any run',int(ok.sum()),'falls per run',F.sum(1).tolist())
E=((Y-Y[:1])[:,ok]**2).sum(-1).mean(-1); tm=[2,5,10,25,50,100,150,200,300,400,490]; print('time s',[t*.02 for t in tm]); print('tracking error cm',100*np.sqrt([float(((Y[0]-r)[ok][:,t-2:t+3]**2).sum(-1).mean()) for t in tm]))
for i,s in enumerate(S[1:],1): print(f'start-state noise {s:g} rad: rms cm',100*np.sqrt([float(E[i][:,t-2:t+3].mean()) for t in tm]),'| median over windows',100*np.array([float(E[i][:,t-2:t+3].mean(1).sqrt().median()) for t in tm]))
v=(q[:,1:,7:]-q[:,:-1,7:]).pow(2).mean((1,2)).sqrt()*50; v=v[ok]; e=E[4][:,100:].mean(1).sqrt()*100; o=v.argsort(); print('floor (1e-4) by quartile of joint speed',[f'speed {float(v[k].mean()):.2f} floor {float(e[k].pow(2).mean().sqrt()):.2f} median {float(e[k].median()):.2f}' for k in o.chunk(4)])
d=(Y[4]-Y[0])[ok][:,100:]; print('floor by body point cm',100*(d**2).sum(-1).mean((0,1)).sqrt().cpu().numpy()); sp=torch.fft.rfft(d*torch.hann_window(d.shape[1],device=D)[None,:,None,None],dim=1).abs().pow(2).sum((0,2,3)); f=np.fft.rfftfreq(d.shape[1],.02); c=(sp.cumsum(0)/sp.sum()).cpu().numpy(); print('floor spectrum: share below Hz',[(h,round(float(c[np.searchsorted(f,h)-1]),2)) for h in (.5,1,2,4,8,16)]); np.savez('floor.npz',E=E.cpu().numpy(),S=S,ok=ok.cpu().numpy()); print('JOB_OK')