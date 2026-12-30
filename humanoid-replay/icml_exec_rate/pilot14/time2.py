"""wall-clock of one clip: parallel search on the card, correction pass on the card or on 8 CPU threads, sequential search on the card. set-up excluded for all. usage: time2.py T,T"""
import sys; A=sys.argv[1]; sys.argv=['cbake.py','x']; from cbake import *; from ttc4 import par; from audit import seqf; import rob; D='cuda:0'
def tm(f): f(); torch.cuda.synchronize(); t=time.time(); f(); torch.cuda.synchronize(); return time.time()-t
torch.set_num_threads(8); c=CTTC(8)
for T in map(int,A.split(',')):
    Q=fresh(0,1,T); W=len(range(0,T-1,20)); o=TTC(W*40); keep=[]; P=tm(lambda:keep.append(par(o,Q,8,40,40,20))); U=keep[-1]; del o; torch.cuda.empty_cache()
    q=Q.cpu(); u=U.cpu(); C.bake(c,q[:,:100],u[:,:16],.5); t=time.time(); C.bake(c,q,u,.5); B=time.time()-t; o=TTC(8); BG=tm(lambda:G.bake(o,Q,U,.5)); del o; torch.cuda.empty_cache(); S=400; f=W/len(range(0,S-1,20)); r={}
    o=TTC(80)
    for I in (4,1): r[f'sequential {I} it.']=f*tm(lambda:seqf(o,Q[:,:S],I,80,40,20,1,2,True))
    del o; torch.cuda.empty_cache(); o=TTC(320); r['sequential 4 it., 4 copies']=f*tm(lambda:rob.opt(o,Q[:,:S],4,80,4,40,20,1,reset=True)); del o; torch.cuda.empty_cache()
    print(f'T {T/50:.0f} s: parallel search {P:.1f} s, correction on CPU {B:.1f} s, on card {BG:.1f} s, total {P+B:.1f} s'); [print(f'   {k} (scaled from 8 s) {v:.1f} s, + CPU correction {v+B:.1f} s = {(v+B)/(P+B):.1f} x ours') for k,v in r.items()]; sys.stdout.flush()
print('JOB_OK')
