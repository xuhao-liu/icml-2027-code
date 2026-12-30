"""quality of every arm on m clips of T frames. usage: exp1.py m T [quick]"""
import sys; from ttc import *
m,T=int(sys.argv[1]),int(sys.argv[2]); quick=len(sys.argv)>3; Q=real(m,T); m=len(Q); t0=time.time(); R=replay_env=TTC(m*4); G=T//KN+8; res={}
def show(nm,U,steps): er,f=replay(R,Q,U); b=torch.stack([er[torch.randint(m,(m,),device=D)].mean() for _ in range(500)]); res[nm]=dict(err=er.cpu().tolist(),fall=f.cpu().tolist(),steps=steps); print(f'{nm:22s} global body error {float(er.mean()):6.2f} cm [{float(b.quantile(.025)):.2f},{float(b.quantile(.975)):.2f}] median {float(er.median()):.2f} falls {100*float(f.mean()):.1f}% simulated depth {steps} steps  s {time.time()-t0:.0f}',flush=True)
print('clips',m,'frames',T,flush=True); show('nominal',torch.zeros(m,G,35,device=D),0)
def do_par(N,p,H=40,E_=20,xy0=True):
    W=len(range(0,T-1,E_)); o=TTC(W*N); tr=[[] for _ in range(p)]
    for a in range(m):
        x=[]; par(o,Q[a:a+1],p,N,H,E_,x,xy0); [tr[i].append(x[i]) for i in range(p)]; torch.cuda.empty_cache()
    for i in range(p):
        if i+1 in (1,2,3,4,6,8,12): U=torch.cat(tr[i]); show(f'par p{i+1} N{N} H{H} E{E_}'+('' if xy0 else ' xy'),torch.nn.functional.pad(U,(0,0,0,max(0,G-U.shape[1]))),(i+1)*H)
    del o; torch.cuda.empty_cache()
def do_seq(I,N,H,E_,mean=False):
    k=max(1,min(m,2048//N)); o=TTC(k*N); O=[]
    for a in range(0,m,k):
        x=Q[a:a+k]; c=len(x); x=torch.cat((x,x[:1].expand(k-c,-1,-1))); O.append(seq(o,x,I,N,H,E_,mean)[:c]); torch.cuda.empty_cache()
    U=torch.cat(O); show(f'seq I{I} N{N} H{H} E{E_}'+(' mean' if mean else ''),torch.nn.functional.pad(U,(0,0,0,max(0,G-U.shape[1]))),len(range(0,T-1,E_))*(I*H+(E_ if mean else 0))); del o; torch.cuda.empty_cache()
if quick:
    do_par(40,8); do_seq(1,80,40,20,True); do_seq(4,80,40,20); do_seq(4,80,40,20,True)
else:
    do_par(40,12); do_seq(4,80,40,20); do_seq(4,80,40,20,True); do_seq(1,80,40,20,True); do_seq(1,80,40,40,True); do_seq(2,80,40,20,True); do_seq(1,1024,40,40,True); do_par(80,8); do_par(40,6,60,20)
json.dump(res,open(f'exp1_{m}_{T}.json','w')); print('JOB_OK')
