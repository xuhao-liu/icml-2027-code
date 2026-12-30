"""cputest.py n clips T : the same unedited replays with the backend chosen by CPU=threads (0: MuJoCo Warp); time per part and errors"""
import sys; A=sys.argv; sys.argv=['x']; from edit import *; sys.argv=A
R_,m,T=map(int,A[1:4]); Q=other(os.environ['SRC'],0,m,T); Q=ema(Q) if HG else Q; g,gy=(.25,0.) if HG else (.8,.3); o=TTC(m*R_); mid=torch.arange(m,device=D).repeat_interleave(R_); U=torch.zeros(m*R_,T//KN+6,35,device=D)
with torch.no_grad():
    for k in range(3):
        t=sync(); R=sim(o,Q,mid,U,g,gy,k); t=sync()-t; print('replay',k,f's {t:.2f}','glob',np.round(R['glob'].view(m,R_).mean(1).cpu().numpy(),2).tolist(),'loc',round(float(R['loc'].mean()),3),'falls',float(R['bad'].mean()),flush=True)
    e=o.e; t=sync()
    for _ in range(200): e.sense(); a=e.net(e.base(),e.C)
    t1=sync()
    for _ in range(200): e.physics(a*0)
    print('ms per control step: policy',round((t1-t)*5,2),'physics',round((sync()-t1)*5,2))
print('JOB_OK')