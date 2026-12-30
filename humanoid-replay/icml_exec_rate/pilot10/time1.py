"""wall-clock of one clip on one card (setup and graph capture excluded for every method). usage: time1.py T,T"""
from p10 import *
def sync(): torch.cuda.synchronize()
def clock(f): f(); sync(); t=time.time(); f(); sync(); return time.time()-t
for T in map(int,sys.argv[1].split(',')):
    Q=fresh(0,1,T); W=len(range(0,T-1,20)); r={}
    o=TTC(W*40); sync(); t=time.time(); U=par(o,Q,8,40,40,20); sync(); t1=time.time()-t; t=time.time(); U=par(o,Q,8,40,40,20); sync(); r['par p8 N40']=time.time()-t; r['par p8 N40 (first call)']=t1; del o; torch.cuda.empty_cache()
    o=TTC(8); bake(o,Q[:,:300],torch.zeros(1,36,35,device=D),.5); sync(); t=time.time(); bake(o,Q,U,.5); sync(); r['bake']=time.time()-t; del o; torch.cuda.empty_cache()
    o=TTC(80)
    for I in (4,1):
        S=min(T,400); seqf(o,Q[:,:S],I,80,40,20,1,2); sync(); t=time.time(); seqf(o,Q[:,:S],I,80,40,20,1,2); sync(); r[f'seq I{I} N80 (scaled from {S} frames)']=(time.time()-t)*len(range(0,T-1,20))/len(range(0,S-1,20))
    del o; torch.cuda.empty_cache(); a=r['par p8 N40']+r['bake']; print(f'T {T/50:.0f} s motion: '+', '.join(f'{k} {v:.1f} s' for k,v in r.items())); print(f"   parallel total {a:.1f} s; seq4 {r[[k for k in r if 'I4' in k][0]]/a:.1f}x, seq4+bake {(r[[k for k in r if 'I4' in k][0]]+r['bake'])/a:.1f}x, seq1+bake {(r[[k for k in r if 'I1' in k][0]]+r['bake'])/a:.1f}x slower",flush=True)
print('JOB_OK')