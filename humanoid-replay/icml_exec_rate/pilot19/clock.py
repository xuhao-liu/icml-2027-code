"""success probability of the current proposal in normal quantiles, pass by pass. usage: clock.py run.pt ref.pt"""
import sys,torch,numpy as np
from statistics import NormalDist
R=torch.load(sys.argv[1]); ref=torch.load(sys.argv[2])['CA'][8,:,:,0]; q=NormalDist().inv_cdf
for nm,C in R.items():
    if nm=='seedA': continue
    o=[]
    for f in (1.,1.5,.7): h=(C[...,1:]<=f*ref[None,:,:,None]).float().mean((1,2,3)); z=np.array([q(min(max(float(x),1e-4),1-1e-4)) for x in h]); s=np.polyfit(np.arange(len(z)),z,1)[0] if len(z)>2 else float('nan'); o.append(f'x{f}: z '+' '.join(f'{x:.2f}' for x in z)+f' slope {s:.3f}')
    print(f'{nm:18s}',' | '.join(o))
