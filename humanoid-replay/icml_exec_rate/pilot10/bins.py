"""where does the error of the 60 s runs come from: 10 s bins, root xy bias and spread over 8 worlds, local error; start noise 0 and 1e-3"""
from p10 import *
Q=fresh(0,12,3000); m,T,_=Q.shape; R=8; o=TTC(m*R); mid=torch.arange(m,device=D).repeat_interleave(R)
for f in ('long_par8_40_bake0.5','long_seq04_80_40_20_bake0.5','long_seq01_80_40_20_bake0.5','long2_seq4_80_40_20','long2_seq4_80_40_20_bake0.5','long_bake_bake0.5'):
    U=torch.load(f+'.pt').to(D)
    for nz in (0.,1e-3):
        o.g.manual_seed(77); cmd,ref=o.window(Q,mid,torch.zeros_like(mid),T+LA,U[mid]); _,_,X=o.run(cmd,ref,T-1,noise=nz); d=100*(X[:,:,:2]-ref[:,1:T,:2]).view(m,R,T-1,2); b=d.mean(1); g=lambda x:[round(float(x[:,i*500:(i+1)*500].mean()),1) for i in range(6)]; tot=d.norm(dim=-1).mean(1); sp=(d-b[:,None]).square().sum(-1).mean(1).mul(R/(R-1)).sqrt(); print(f'{f[5:]:28s} noise {nz:g}: xy error by 10 s {g(tot)} | bias {g(b.norm(dim=-1))} | spread between worlds {g(sp)}',flush=True)
print('JOB_OK')