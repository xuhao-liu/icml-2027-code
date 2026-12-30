"""worker of hyb.py: simulates replays on CPU threads. run through fcpu.py with argument = socket path"""
import sys; A=sys.argv; sys.argv=['x']; from edit import *; sys.argv=A
from multiprocessing.connection import Client
c=Client(A[1],authkey=b'x'); OO={}; Q=None
with torch.no_grad():
    while True:
        try: k,a=c.recv()
        except EOFError: break
        if k=='Q': Q=torch.from_numpy(a); c.send(1); continue
        mid,U,g,gy,seed,noise=a; n=len(mid)
        if n not in OO: OO[n]=TTC(n)
        R=sim(OO[n],Q,torch.from_numpy(mid),torch.from_numpy(U),g,gy,seed,noise); c.send({x:v.numpy() for x,v in R.items() if x!='ST'})
