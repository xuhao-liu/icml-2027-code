"""response data from the training part of the second motion source (train_idx.npy). usage: jdx.py outdir seed rounds     env TRK=h: second tracker"""
import os,sys; sys.path[:0]=['/data/private/user8/opensource/icml_exec_rate/pilot20']; HG=os.environ.get('TRK')=='h'; A_=sys.argv; sys.argv=['x','r','n','o']; from jd import *; sys.argv=A_; import time
if HG: sys.path.insert(0,'/data/private/user8/opensource/icml_exec_rate/pilot11'); from hg import HTTC,ema; TTC=HTTC
import json; src,seed,RD,NBAT=sys.argv[1],int(sys.argv[2]),int(sys.argv[3]),int(sys.argv[4]); L='/home/user8/borderline_run_storage/rejoin_learn_20261222/'; zz=np.load(L+src,allow_pickle=True); nn_=zz['n']; s0=np.cumsum(nn_)-nn_; q=zz['q']; ok=lambda x:np.abs(2*(x[:,3]*x[:,5]-x[:,4]*x[:,6])).max()<np.sin(np.pi/3)
rg=np.random.default_rng(seed); O=[(i,int(k)) for i in range(len(nn_)) for k in range(0,nn_[i]-405,400) if ok(q[s0[i]+k:s0[i]+k+400])]
O=np.array(O); rg.shuffle(O); B=20; N=40; T=400; o=TTC(B*N); o.g.manual_seed(5000+seed); AJ=torch.load(os.path.join('/data/private/user8/opensource/icml_exec_rate/pilot20','j0.pt'))['A'].to(D); t0_=time.time(); buf=[]; tot=0; G=T//KN+6; mid=torch.arange(B,device=D).repeat_interleave(N); print('pieces',len(O),flush=True); nf=0
for b in range(min(NBAT,len(O)//B)):
    id=O[b*B:(b+1)*B]; Q=torch.tensor(np.stack([q[s0[i]+j:s0[i]+j+400] for i,j in id]).astype('f')).to(D); Q=ema(Q) if HG else Q
    for r in range(RD):
        U=torch.zeros(B,G,35,device=D) if r==0 else .6*torch.rand(B,1,1,device=D,generator=o.g)*torch.randn(B,G,35,device=D,generator=o.g)*SC_
        sp=torch.exp(torch.rand(B,device=D,generator=o.g)*np.log(1/.3)+np.log(.3)); Z=sp[:,None,None,None]*torch.randn(B,N,G,35,device=D,generator=o.g); Z[:,0]=0.; V=U[:,None]+Z*SC_; cmd,ref=o.window(Q,mid,torch.zeros_like(mid),T+LA,V.flatten(0,1)); QV=[]
        _,_,X,XV=runv(o,cmd,ref,T-1); fall=((X[:,:,2]-ref[:,1:T,2]).abs()>.25).view(B,N,-1); E0=[]
        for t in range(0,T-41,20):
            h=head(Q[:,t]); e=errs(o,X,ref,cmd,h.repeat_interleave(N,0),t).view(B,N,420); E0.append(e[:,0]); ok=~fall[:,:,:t+40].any(2).any(1)&(e.square().sum(2).max(1).values<.3)
            if t==0 or not ok.any(): continue
            qs,vs=X.view(B,N,-1,36)[:,0,t-1],XV.view(B,N,-1,35)[:,0,t-1]; c=ctx(o,Q,U,torch.arange(B,device=D),torch.full((B,),t,device=D),qs,vs); z=rotxy(feat8(Z,t//KN),h).flatten(2); buf.append((c[ok].cpu(),z[ok].half().cpu(),(e[ok]*30).half().cpu(),torch.full((int(ok.sum()),),1000000+int(seed)*100000*0+b*100+r))); tot+=int(ok.sum())


from rj_net import loadnet
c_,X_,E_=[torch.cat([x[i] for x in buf]) for i in range(3)]; nm=zz['name'] if 'name' in zz.files else None; print('windows',len(c_),'of',min(NBAT,len(O)//B)*B*RD*17)
def bat(i): x,e=X_[i].to(D).float(),E_[i].to(D).float(); s_=x[:,1:].std((1,2)).clamp(min=.05); x=x-x.mean(1,keepdim=True); e=e-e.mean(1,keepdim=True); return c_[i].to(D),x/s_[:,None,None],e/s_[:,None,None]
for f in sys.argv[5:]:
    M=loadnet(f); a=b_=0; r=[]
    with torch.no_grad():
        for i in torch.arange(len(c_)).split(256): C,x,e=bat(i); u=(e-M.pred(C,x)).square().sum((1,2)); v=e.square().sum((1,2)); a+=float(u.sum()); b_+=float(v.sum()); r.append(1-u/v)
    r=torch.cat(r); z_=((c_.to(D)-M.mu)/M.sd).abs(); print(f,f'explained share {1-a/b_:.3f} median window {float(r.median()):.3f} windows below zero {100*float((r<0).float().mean()):.0f}% | context values beyond 5 sd {100*float((z_>5).float().mean()):.2f}%',flush=True)
print('JOB_OK')
