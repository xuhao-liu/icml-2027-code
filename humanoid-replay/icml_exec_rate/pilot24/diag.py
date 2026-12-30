"""where does the whole-motion error come from? 16 noisy replays of each corrected command: common offset against spread between replays of the same command, per clip and over time.   usage: diag.py prefix first m T arm-file ...   env TRK=h"""
import os,sys,time; P_='/data/private/user8/opensource/icml_exec_rate/'; sys.path[:0]=[P_+'pilot20',P_+'pilot10']; A_=sys.argv; sys.argv=['x','r','n','o']; os.environ.setdefault('FAST','1'); from rj import *; from p10 import fresh; sys.argv=A_
pre=sys.argv[1]; first,m,T=map(int,sys.argv[2:5]); HG=os.environ.get('TRK')=='h'
if HG: sys.path.insert(0,P_+'pilot11'); from hg import HTTC,ema; TTC=HTTC
Q=fresh(first,m,T); Q=ema(Q) if HG else Q; m=len(Q); R=16; o=TTC(m*R); mid=torch.arange(m,device=D).repeat_interleave(R); OUT={}
for f in sys.argv[5:]:
    a=torch.load(f); V=a['V'].to(D); U=a['U'].to(D); G=V.shape[1]; U=U[:,:G]; r={}
    for nm,C in (('corrected',V),('plain',U)):
        X=[]; S=None; z=torch.zeros(m*R,dtype=torch.long,device=D); ids=torch.arange(m*R,device=D)
        for t0 in range(0,T-1,KN):
            b=t0//KN; F_=C[mid,b:b+3]; cmd,ref=o.window(Q,mid,z+t0,KN+LA,F_); _,S,x=o.run(cmd,ref,KN,S,None if S is None else ids,None if S is None else z.bool(),keep=KN,noise=1e-3 if S is None else 0.); X.append((x[:,:,:2]-ref[:,1:KN+1,:2]))
        X=torch.cat(X,1).view(m,R,-1,2).cpu(); mu=X.mean(1); r[nm]=dict(common=mu.square().sum(2),spread=(X-mu[:,None]).square().sum(3).mean(1)*R/(R-1)); c,s=r[nm]['common'],r[nm]['spread']; sec=[int(v*50)-1 for v in (5,10,20,30,40,50,59)]; print(f"{os.path.basename(f)[:46]:46s} {nm:9s} rms offset cm: common {100*float(c.mean().sqrt()):.1f} spread {100*float(s.mean().sqrt()):.1f} | spread at 5,10,20,30,40,50,59 s",' '.join(f'{100*float(s[:,i].mean().sqrt()):.1f}' for i in sec),'| median over clips of spread at 59 s',f'{100*float(s[:,-50:].mean(1).sqrt().median()):.1f}',flush=True)
    OUT[f]=r; OUT[f]['edit']=(U/SC_.cpu().to(D)).cpu()
torch.save(OUT,pre+'.pt'); print('JOB_OK')
