"""parallel passes, then drift trimming with averaged replicas. usage: exp4.py m T N first p,p,..."""
import sys; from ttc4 import *
m,T,N,first=map(int,sys.argv[1:5]); ps=[int(x) for x in sys.argv[5].split(',')]; Q=real(first+m,T)[first:]; t0=time.time(); R=TTC(m*4); G=T//KN+8; res={}; H,E_=40,20; W=len(range(0,T-1,E_)); pad=lambda U:torch.nn.functional.pad(U,(0,0,0,max(0,G-U.shape[1])))
def show(nm,U,steps): er,f=replay(R,Q,pad(U)); b=torch.stack([er[torch.randint(m,(m,),device=D)].mean() for _ in range(500)]); res[nm]=dict(err=er.cpu().tolist(),fall=f.cpu().tolist(),steps=steps); print(f'{nm:26s} global body error {float(er.mean()):6.2f} cm [{float(b.quantile(.025)):.2f},{float(b.quantile(.975)):.2f}] median {float(er.median()):.2f} falls {100*float(f.mean()):.1f}% depth {steps}  s {time.time()-t0:.0f}',flush=True)
show('nominal',torch.zeros(m,G,35,device=D),0); o=TTC(W*N); tb=TTC(W*40); P={p:[] for p in ps}; Z={(p,k):[] for p in ps for k in (1,2,4)}
for a in range(m):
    x=[]; par(o,Q[a:a+1],max(ps),N,H,E_,x)
    for p in ps:
        u=pad(x[p-1]); P[p].append(u); tr=[]; trim(tb,Q[a:a+1],u,3+4,H,E_,trace=tr,warm=3,noise=1e-3); [Z[p,k].append(tr[2+k]) for k in (1,2,4)]
    torch.cuda.empty_cache()
for p in ps: show(f'par p{p} N{N}',torch.cat(P[p]),p*H); [show(f'par p{p} N{N} + avg trim x{k}',torch.cat(Z[p,k]),p*H+(3+k)*E_) for k in (1,2,4)]
json.dump(res,open(f'exp4_{m}_{T}_{N}_{first}.json','w')); print('JOB_OK')
