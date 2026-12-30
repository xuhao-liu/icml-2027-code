"""whole-run error of saved commands, plain and after the correction pass. usage: ev.py first m T file.pt[:arm substring] ...  ('cem' = the present 8 x 40 search, computed here)"""
import sys; sys.path[:0]=['/data/private/user8/opensource/icml_exec_rate/pilot10']; from p10 import *
first,m,T=map(int,sys.argv[1:4]); Q=fresh(first,m,T); m=len(Q); o8=TTC(m*8); G=T//KN+6; pad=lambda U:torch.nn.functional.pad(U[:,:G],(0,0,0,max(0,G-U.shape[1]))); R={}
def show(nm,U):
    U=pad(U.to(D)); a=[]
    for V in (U,bake(o8,Q,U,.5)): g,l,f=score(o8,Q,pad(V)); a+=[g,l,f]
    R[nm]=torch.stack(a).cpu(); torch.save(R,f'ev_{first}_{m}_{T}.pt'); print(f'{nm:44s} plain {a[0].mean():6.2f} cm local {a[1].mean():.2f} falls {100*a[2].mean():.0f}% | corrected {a[3].mean():6.2f} cm median {a[3].median():.2f} local {a[4].mean():.2f} falls {100*a[5].mean():.0f}%',flush=True)
for f in sys.argv[4:]:
    if f=='cem':
        W=len(range(0,T-1,20)); k=max(1,min(m,8192//(W*40))); o=TTC(k*W*40); O=[]
        for s in range(0,m,k): y=Q[s:s+k]; c=len(y); y=torch.cat((y,y[:1].expand(k-c,-1,-1))); O.append(par(o,y,8,40,40,20)[:c])
        del o; torch.cuda.empty_cache(); show('cem 8x40',torch.cat(O)); continue
    p,_,q=f.partition(':'); z=torch.load(p)
    for a in z:
        if q in a: show(p+' '+a,z[a]['U'])
print('JOB_OK')
