"""what does the adaptive lower bound say on real windows? prior = spread of the controllable error over windows, target = measured cost after the step"""
import sys,glob,torch,numpy as np
F=[torch.load(f,weights_only=False) for f in sorted(glob.glob(sys.argv[1]+'_[0-9][0-9].pt'))]; ok=[a['J0']<.1 for a in F]; c=lambda f:torch.cat([f(a)[o].float() for a,o in zip(F,ok)]).numpy()
th=c(lambda a:a['ctrl']); J=c(lambda a:a['J0']); st=c(lambda a:a['one'][:,0]); s=c(lambda a:a['noise_ctrl']/a['k']); R=c(lambda a:a['R']); l=c(lambda a:a['l']); v=np.sort(th.mean(0))[::-1]; T=v.sum(); D=st.mean()-(J.mean()-T); G=max(0,max(j+1-D/v[j] for j in range(len(v))))
def W(c,w,D):
    if D>=c.sum(): return 0.
    lo,hi=0.,1e6
    for _ in range(200):
        m=(lo+hi)/2; lo,hi=(lo,m) if np.minimum(c,m*np.sqrt(w)).sum()>D else (m,hi)
    return (w*np.maximum(1/(lo*np.sqrt(w))-1/c,0)).sum()
B=J.mean()-T; sm=s.mean(); print(sys.argv[1],'windows',len(J),f'start {1e4*J.mean():.1f} controllable {1e4*T:.1f} left after the step {1e4*D:.1f} (eta {D/T:.2f}) noise per direction {1e4*sm:.3f} cm^2 | geometric bound {G:.2f} | noise bound, any probes {sm*W(v,np.ones(len(v)),D):.3f} | noise bound with probes as large as the step {sm*B/(R**2).mean()*W(v,1/l.mean(0),D):.3f}'); 
for e in (.1,.03,.01): print(f'  if the step left only {e:.0%} of the controllable error: geometric {max(0,max(j+1-e*T/v[j] for j in range(len(v)))):.1f}, noise with step-sized probes {sm*B/(R**2).mean()*W(v,1/l.mean(0),e*T):.1f}')
