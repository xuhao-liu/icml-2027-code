"""what is left after many passes: selected clips, offset over time (robust replays), executed edits, saturation"""
import sys; A=sys.argv; sys.argv=['x']; from core import *; sys.argv=A
resp=A[1]; ids=[int(v) for v in A[2].split(',')]; it,L,M=map(int,A[3].split()); P=[dict(q.split('=') for q in A[4].split(','))]
Q=other(os.environ['SRC'],0,20,1500); Q=ema(Q) if HG else Q; Q=Q[ids]; m=len(Q); E=Ed(Q,resp); U,UB=E.edit(it,L,M,P); U=UB[0]
R=E.sims(torch.arange(m,device=D).repeat_interleave(16),U.repeat_interleave(16,0),4321); off=R['off'].view(m,16,-1,2)*100; mu=off.mean(1); sd=(off-mu[:,None]).square().sum(-1).mean(1).sqrt(); ex=(R['U'].view(m,16,E.G,35)/SC_).square().mean(3).sqrt().mean(1); q=R['q'].view(m,16,-1,36); z=R['sat'].view(m,16,-1,2).mean((1,3)); bw=R['badw'].view(m,16,-1).mean(1); spd=(Q[:,10:,:2]-Q[:,:-10,:2]).norm(dim=-1)*5
R0=E.sims(torch.arange(m,device=D).repeat_interleave(16),0*U.repeat_interleave(16,0),4321); m0=(R0['off'].view(m,16,-1,2)*100).mean(1)
f=lambda x:' '.join(f'{float(v):4.0f}' for v in x)
for i,c in enumerate(ids):
    print(f'clip {c} glob {float(R["glob"].view(m,16)[i].mean()):.1f} loc {float(R["loc"].view(m,16)[i].mean()):.1f} fall {float(R["bad"].view(m,16)[i].mean()):.2f}'); s=slice(0,None,5)
    print('  |off0| ',f(m0[i].norm(dim=-1)[s])); print('  |off|  ',f(mu[i].norm(dim=-1)[s])); print('  spread ',f(sd[i][s])); print('  edit   ',f(10*ex[i][s])); print('  sat    ',f(100*z[i][s])); print('  fallen ',f(100*bw[i][::3])); print('  speed  ',f(100*spd[i][::50])); print('  refz   ',f(100*Q[i,::50,2]))
torch.save(dict(U=U.cpu(),ids=ids),A[5])
