"""how does a tracker react to a constant horizontal shift of its command (no run-time feedback)? shift [m] in world x"""
import sys; A=sys.argv; sys.argv=['x']; from core import *; sys.argv=A
Q=other(os.environ['SRC'],0,20,1500); Q=ema(Q) if HG else Q; Q=Q[:,:1000]; m=len(Q); sh=[0.,.1,.3,1.,3.,7.]; R=4; n=m*len(sh)*R; G=1000//KN+6
mid=torch.arange(m,device=D).repeat_interleave(R).repeat(len(sh)); U=torch.zeros(n,G,35,device=D); s=torch.tensor(sh,device=D).repeat_interleave(m*R); U[:,:,0]=s[:,None]
for g,gy in ((0.,0.),):
    r=sim(TTC(n),Q,mid,U,g,gy,4321); o=r['off'].view(len(sh),m,R,-1,2).mean(2)*100; b=r['badw'].view(len(sh),m,R,-1).mean(2)
    for i,v in enumerate(sh): d=(o[i]-o[0]); ok=((b[i].amax(1)+b[0].amax(1))==0); print(f'shift {v:4.1f} m: robot moved in x by (cm, median over clips that never fall, after 0.4 1 2 5 10 20 s)',[round(float(d[ok][:,k,0].median()),1) for k in (2,5,10,25,50,99)],f'local {float(r["loc"].view(len(sh),m*R)[i].log().mean().exp()):.2f} global {float(r["glob"].view(len(sh),m*R)[i].log().mean().exp()):.1f} falls {100*float(r["bad"].view(len(sh),m*R)[i].mean()):.1f}%',flush=True)
