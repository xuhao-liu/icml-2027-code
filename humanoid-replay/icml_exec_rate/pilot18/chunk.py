"""sequential search inside chunks that run side by side, then the correction pass. usage: chunk.py first m T out L,W ...   chunk length and warm-up in frames (multiples of 20)"""
import sys,json,time; sys.path[:0]=['/data/private/user8/opensource/icml_exec_rate/pilot10']; from p10 import *
def chunks(Q,L_,Wm,N=80,I=4,cap=8000):
    """returns joined knots; knot j of the motion comes from the chunk that owns frame 10*j"""
    m,T,_=Q.shape; st=list(range(0,T-1,L_)); s0=[max(0,s-Wm) for s in st]; Lw=L_+Wm+20; idx=[(c,k) for c in range(m) for k in range(len(st))]; X=torch.stack([Q[c][(torch.arange(Lw,device=D)+s0[k]).clamp(max=T-1)] for c,k in idx]); k=max(1,min(len(idx),cap//N)); o=TTC(k*N); O=[]
    for s in range(0,len(idx),k): y=X[s:s+k]; n=len(y); y=torch.cat((y,y[:1].expand(k-n,-1,-1))); O.append(seqf(o,y,I,N,40,20,1,2,True)[0][:n]); torch.cuda.empty_cache()
    V=torch.cat(O).view(m,len(st),-1,35); G=T//KN+6; U=torch.zeros(m,G,35,device=D)
    for q,s in enumerate(st): a=s//KN+(1 if q else 0); b=min(G,(s+L_)//KN+1) if q<len(st)-1 else G; j=torch.arange(a,b,device=D); U[:,j]=V[:,q,(j-s0[q]//KN).clamp(max=V.shape[2]-1)]
    return U,len(range(0,Lw-1,20))*(I*40+20)
if __name__=='__main__':
    first,m,T=map(int,sys.argv[1:4]); out=sys.argv[4]; Q=fresh(first,m,T); m=len(Q); o8=TTC(m*8); res={}; t0=time.time()
    for a in sys.argv[5:]:
        L_,Wm=map(int,a.split(',')); U,st=chunks(Q,L_,Wm)
        for nm,V in ((f'chunk{L_}_{Wm}',U),(f'chunk{L_}_{Wm}_bake0.5',bake(o8,Q,U,.5))): g,l,f=score(o8,Q,V); res[nm]=dict(glob=g.cpu().tolist(),loc=l.cpu().tolist(),fall=f.cpu().tolist(),steps=st); json.dump(res,open(out+'.json','w')); torch.save(V.cpu(),f'{out}_{nm}.pt'); print(f'{nm:26s} replay {float(g.mean()):.2f} cm local {float(l.mean()):.2f} falls {100*float(f.mean()):.1f}% search steps {st}  s {time.time()-t0:.0f}',flush=True)
    print('JOB_OK')
