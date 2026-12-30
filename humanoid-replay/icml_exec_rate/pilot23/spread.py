"""is the residual error after the correction a shift shared by all noisy copies, or a spread between copies?"""
import os,sys; P_='/data/private/user8/opensource/icml_exec_rate/'; sys.path[:0]=[P_+'pilot20',P_+'pilot10']; from rj import *
T=3000; I=[7,10,14,3,1,12,17]; Q=torch.cat([fresh(i,1,T) for i in I]); m=len(I); R=16; o=TTC(m*R); mid=torch.arange(m,device=D).repeat_interleave(R)
for f in ('s2_cem:8-40.pt','s2_cem:2-16.pt','s2_3-10-30-100-300_3_5_3_.2.pt'):
    z=torch.load(f)
    for k in 'UV':
        U=z[k][I].to(D); o.g.manual_seed(1); cmd,ref=o.window(Q,mid,torch.zeros_like(mid),T+LA,U[mid]); _,_,X=o.run(cmd,ref,T-1,noise=1e-3); d=(X[:,:,:2]-ref[:,1:T,:2]).view(m,R,T-1,2); mean=d.mean(1).norm(dim=-1); sp=(d-d.mean(1,keepdim=True)).square().sum(-1).mean(1).sqrt(); y=lambda q:torch.atan2(2*(q[...,3]*q[...,6]+q[...,4]*q[...,5]),1-2*(q[...,5]**2+q[...,6]**2)); a=y(X)-y(ref[:,1:T]); a=torch.atan2(a.sin(),a.cos()).view(m,R,-1); print(f[3:22],k,'| shared cm',' '.join(f'{100*float(v):5.0f}' for v in mean.mean(1)),'| spread cm',' '.join(f'{100*float(v):5.0f}' for v in sp.mean(1)),'| heading shared deg',' '.join(f'{57.3*float(v):4.1f}' for v in a.mean(1).abs().mean(1)),'| heading spread deg',' '.join(f'{57.3*float(v):4.1f}' for v in a.std(1).mean(1)),flush=True)
