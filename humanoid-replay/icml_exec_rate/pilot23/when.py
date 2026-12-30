import os,sys; P_='/data/private/user8/opensource/icml_exec_rate/'; sys.path[:0]=[P_+'pilot20',P_+'pilot10']; from rj import *
T=3000; I=[7,10,14,3]; Q=torch.cat([fresh(i,1,T) for i in I]); m=len(I); R=16; o=TTC(m*R); mid=torch.arange(m,device=D).repeat_interleave(R); y=lambda q:torch.atan2(2*(q[...,3]*q[...,6]+q[...,4]*q[...,5]),1-2*(q[...,5]**2+q[...,6]**2)); G=T//KN+6
sp=lambda q:((q[:,1:,:2]-q[:,:-1,:2]).norm(dim=-1)*50)
for f in (None,'s2_cem:8-40.pt','k1_R:10-30-100_2_5_4_.2_3_.2.pt'):
    U=torch.load(f)['V'][I].to(D) if f else torch.zeros(m,G,35,device=D); o.g.manual_seed(1); cmd,ref=o.window(Q,mid,torch.zeros_like(mid),T+LA,U[mid]); _,_,X=o.run(cmd,ref,T-1,noise=1e-3); d=(X[:,:,:2]-ref[:,1:T,:2]).view(m,R,T-1,2); s=(d-d.mean(1,keepdim=True)).square().sum(-1).mean(1).sqrt(); a=y(X)-y(ref[:,1:T]); a=torch.atan2(a.sin(),a.cos()).view(m,R,-1); hs=57.3*a.std(1)
    for c in range(m): print((f or 'none')[:8],'clip',I[c],'spread cm by 5 s',' '.join(f'{100*float(s[c,t]):4.0f}' for t in range(240,T-1,250)),'| heading spread deg',' '.join(f'{float(hs[c,t]):4.1f}' for t in range(240,T-1,250)),flush=True)
for c in range(m): v=sp(Q[c:c+1])[0]; print('speed m/s by 5 s clip',I[c],' '.join(f'{float(v[t-240:t+10].mean()):4.1f}' for t in range(240,T-1,250)))
