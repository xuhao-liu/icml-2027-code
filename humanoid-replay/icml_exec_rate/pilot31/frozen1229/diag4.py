"""our command against the command found by the tuned search on selected clips: offset over time, size of the edits (horizontal, joints), and what our linear model still predicts to gain"""
import sys; A=sys.argv; sys.argv=['x']; from core import *; sys.argv=A
resp=A[1]; ids=[int(v) for v in A[2].split(',')]; it,L,M=map(int,A[3].split()); P=[dict(q.split('=') for q in A[4].split(','))]
Q=other(os.environ['SRC'],0,20,1500); Q=ema(Q) if HG else Q; Q=Q[ids]; m=len(Q); E=Ed(Q,resp); U,UB=E.edit(it,L,M,P); V=torch.load(A[5])['U'].to(D)[ids][:,:E.G]; f=lambda x:' '.join(f'{float(v):5.0f}' for v in x)
C={'none':0*UB[0],'ours':UB[0],'search':V}; O={}
for nm,U in C.items():
    R=E.sims(torch.arange(m,device=D).repeat_interleave(16),U.repeat_interleave(16,0),4321); off=R['off'].view(m,16,-1,2)*100; mu=off.mean(1); O[nm]=dict(mu=mu,sd=(off-mu[:,None]).square().sum(-1).mean(1).sqrt(),g=R['glob'].view(m,16).mean(1),l=R['loc'].view(m,16).mean(1),f=R['bad'].view(m,16).mean(1),xy=(R['U'].view(m,16,E.G,35)[...,:2]).mean(1)*100,plan=U[...,:2]*100,j=(U[...,6:]/SC_[6:]).square().mean(-1).sqrt()*10,z=(U[...,2:6]/SC_[2:6]).square().mean(-1).sqrt()*10,sat=R['sat'].view(m,16,-1,2).mean((1,3))*100)
for i,c in enumerate(ids):
    h=torch.nn.functional.normalize(Q[i,10:,:2]-Q[i,:-10,:2],dim=-1,eps=1e-6); v=(Q[i,10:,:2]-Q[i,:-10,:2]).norm(dim=-1)*500; k=slice(0,None,5); fr=(10*torch.arange(E.G,device=D)).clamp(max=len(h)-1); H=h[fr]; print(f'== clip {c} speed cm/s',f(v[fr][k]))
    for nm,o in O.items():
        n=min(len(o['mu'][i]),E.G); al=(o['mu'][i][:n]*H[:n]).sum(1); print(f'{nm:7s} g {float(o["g"][i]):.1f} l {float(o["l"][i]):.1f} f {float(o["f"][i]):.2f}\n   |offset| ',f(o['mu'][i][:n].norm(dim=1)[k]),'\n   along    ',f(al[k]),'\n   spread   ',f(o['sd'][i][:n][k]),'\n   |xy plan|',f(o['plan'][i].norm(dim=1)[k]),'\n   |xy exec|',f(o['xy'][i].norm(dim=1)[k]),'\n   joints   ',f(o['j'][i][k]),'\n   tilt,z   ',f(o['z'][i][k]),'\n   sat      ',f(o['sat'][i][k]))
