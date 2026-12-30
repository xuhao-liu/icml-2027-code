"""error over time of the unedited command and of a saved edit, 4 replays each. usage: trace.py first m T saved.pt out.json"""
import sys; A=sys.argv; sys.argv=['x']; from edit import *; sys.argv=A
first,m,T=map(int,A[1:4]); Q=other(os.environ['SRC'],first,m,T); Q=ema(Q) if HG else Q; E=Editor(Q,None); z=torch.load(A[4]); U=list(z.values())[0].float().to(D); print(list(z)[0],U.shape); M=4; o={}
for nm,u in (('none',0*U),('ours',U)):
    R=E.sims(torch.arange(m,device=D).repeat_interleave(M),u.repeat_interleave(M,0),4242); e=100*R['E'].norm(dim=-1).mean(2).view(m,M,-1).mean(1); off=R['off'].view(m,M,-1,2).mean(1); o[nm]=dict(e=[[round(float(v),2) for v in r[::5]] for r in e],off=[[[round(float(w),3) for w in v] for v in r[::2]] for r in off],g=[round(float(v),2) for v in R['glob'].view(m,M).mean(1)]); print(nm,float(R['glob'].log().mean().exp()))
o['xy']=[[[round(float(w),3) for w in v] for v in r] for r in Q[:,::20,:2]]; json.dump(o,open(A[5],'w')); print('JOB_OK')
