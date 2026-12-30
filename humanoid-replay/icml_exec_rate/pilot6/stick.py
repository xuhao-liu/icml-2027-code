"""existing 3072 HY-Motion clips (192 prompts x 16 seeds): how often does HoloMotion v2.0 fall, and is falling a property of the prompt or of the seed?"""
import sys,numpy as np,torch
sys.argv=['track.py','x','x']; src=open('/data/private/user8/opensource/icml_exec_rate/pilot6/track.py').read(); a,b=src.index("D='cuda:0'"),src.index("n=2048"); c=src.index("t0=time.time(); EX")
exec(src[:a]+"D='cuda:0'; z=np.load('v11.npz'); Q=z['Q'][0]; jobs=z['jobs']; T=Q.shape[1]\n"+src[b:c])
pr=jobs[:,0]; S=[];F_=[]
for w in range(3): _,s,f=roll(Q,100*(w+1)); S.append(s); F_.append(f)
f=(torch.stack(F_,1)<T); lab=(f.sum(1)>=2).numpy(); print('clips',len(lab),'fall rate per world',[round(100*float(x),2) for x in f.float().mean(0)],'clip failed (2 of 3)',round(100*lab.mean(),2),'% ; worlds disagree on',round(100*float(((f.sum(1)>0)&(f.sum(1)<3)).float().mean()),2),'% of clips')
u=np.unique(pr); p=np.array([lab[pr==k].mean() for k in u]); P=lab.mean(); w=np.mean([lab[pr==k].var(ddof=1) for k in u]); print('share of failure variance between prompts',round(1-w/(P*(1-P)),3)); print('prompts by failures out of 16: 0:',int((p==0).sum()),'1-4:',int(((p>0)&(p<=.25)).sum()),'5-11:',int(((p>.25)&(p<.75)).sum()),'12-15:',int(((p>=.75)&(p<1)).sum()),'16:',int((p==1).sum()))
t=torch.stack(F_,1).min(1).values.numpy()[lab]; print('time of the fall, s, quartiles',np.percentile(t,[25,50,75])*.02); np.savez('stick.npz',lab=lab,pr=pr,S=torch.stack(S,1).numpy(),F=torch.stack(F_,1).numpy()); print('JOB_OK')