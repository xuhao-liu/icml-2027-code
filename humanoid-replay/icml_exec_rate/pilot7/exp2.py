"""drift trimming and the no-exchange baseline, on the clips of exp1. usage: exp2.py m T"""
import sys; from ttc2 import *
m,T=int(sys.argv[1]),int(sys.argv[2]); Q=real(m,T); t0=time.time(); R=TTC(m*4); G=T//KN+8; res={}; H,E_,N=40,20,40; W=len(range(0,T-1,E_)); pad=lambda U:torch.nn.functional.pad(U,(0,0,0,max(0,G-U.shape[1])))
def show(nm,U,steps): er,f=replay(R,Q,pad(U)); b=torch.stack([er[torch.randint(m,(m,),device=D)].mean() for _ in range(500)]); res[nm]=dict(err=er.cpu().tolist(),fall=f.cpu().tolist(),steps=steps); print(f'{nm:26s} global body error {float(er.mean()):6.2f} cm [{float(b.quantile(.025)):.2f},{float(b.quantile(.975)):.2f}] median {float(er.median()):.2f} falls {100*float(f.mean()):.1f}% depth {steps}  s {time.time()-t0:.0f}',flush=True)
show('nominal',torch.zeros(m,G,35,device=D),0); tb=TTC(m*W)
tr=[]; trim(tb,Q,torch.zeros(m,G,35,device=D),6,H,E_,trace=tr); [show(f'trim only x{i+1}',tr[i],(i+1)*E_) for i in (0,1,2,3,5)]
o=TTC(W*N); P=[[] for _ in range(12)]; I=[[] for _ in range(3)]
for a in range(m):
    x=[]; par(o,Q[a:a+1],12,N,H,E_,x); [P[i].append(x[i]) for i in range(12)]
    for i,k in enumerate((1,2,4)): I[i].append(indep(o,Q[a:a+1],k,N,H,E_))
    torch.cuda.empty_cache()
for i in (0,1,3,7,11):
    U=pad(torch.cat(P[i])); show(f'par p{i+1}',U,(i+1)*H); tr=[]; trim(tb,Q,U,6,H,E_,trace=tr); [show(f'par p{i+1} + trim x{k+1}',tr[k],(i+1)*H+(k+1)*E_) for k in (2,5)]
for i,k in enumerate((1,2,4)):
    U=pad(torch.cat(I[i])); show(f'indep I{k}',U,k*(H+20)); tr=[]; trim(tb,Q,U,6,H,E_,trace=tr); [show(f'indep I{k} + trim x{j+1}',tr[j],k*(H+20)+(j+1)*E_) for j in (2,5)]
json.dump(res,open(f'exp2_{m}_{T}.json','w')); print('JOB_OK')
