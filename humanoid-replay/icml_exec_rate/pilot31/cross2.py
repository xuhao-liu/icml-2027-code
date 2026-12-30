"""2x2 table: response learned with / without feedback, evaluated on held-out windows with / without feedback. usage: cross.py"""
import sys,glob; sys.argv=['x']; from tr2 import *
def data(d):
    P=[torch.load(f) for f in sorted(glob.glob(f'/dev/shm/xr31/{d}/*.pt'))]; cx,e0,f,e,fid,rd=[torch.cat([p[i] for p in P]) for i in range(6)]
    te=torch.nonzero((fid%1000)%20==7)[:,0]; te=te[torch.randperm(len(te),generator=torch.Generator().manual_seed(2))][:12000]; return torch.cat((cx[te].float(),e0[te].float()),1),f[te],e[te],(fid//10**6)[te]
@torch.no_grad()
def share(M,z):
    c,f,e,s=z; T=torch.zeros(3,2,device=D)
    for i in torch.arange(len(c)).split(500):
        x,y=f[i].to(D).float(),e[i].to(D).float(); x=x-x.mean(1,keepdim=True); y=y-y.mean(1,keepdim=True); T.index_add_(0,s[i].to(D),torch.stack(((y-M.pred(c[i].to(D),x)).square().sum((1,2)),y.square().sum((1,2))),1))
    a=T.sum(0); return [round(float(1-u/v),3) for u,v in T.tolist()]+[round(float(1-a[0]/a[1]),3)]
for t,p,q,c in (('HoloMotion','r2_','bm','r2cm'),('Humanoid-GPT','r2h_','bh','r2ch')):
    Z={k:data(q+k) for k in ('iv','ex')}
    for n in ('fb','nf','s0','c2',c+'fb_all_0.03',c+'iv_all_0.03',c+'ex_all_0.03',c+'s0_1000_0.3',c+'all_all_0.03'):
        M=load2((p if n in ('fb','nf','s0','c2') else '')+n+'.pt'); print(t,n,{('with feedback' if k=='iv' else 'without'):share(M,Z[k]) for k in ('iv','ex')},flush=True)
print('JOB_OK')