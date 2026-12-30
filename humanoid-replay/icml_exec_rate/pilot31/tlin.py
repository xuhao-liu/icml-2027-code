"""lin.py against the dense construction of wr.py on random responses"""
from lin import *
T=1500; g=.8; torch.manual_seed(0); s=Lin(T,g); W,G=s.W,s.G; c=2
A0=JR('../pilot29/rjx.pt').net.A0.detach()/30; A=A0*(1+.3*torch.randn(c,W,280,420,device=D)); a=torch.rand(c,W,device=D)*6; h=torch.stack((a.cos(),a.sin()),-1); sat=(torch.rand(c,T//KN,2,device=D)>.05).float(); e=torch.randn(c,W,420,device=D)*.02; o=torch.randn(c,W,2,device=D)*.1
t=time.time(); s.build(A,h,sat); H,gg=s.normal(e,o,torch.ones(c,device=D),2*torch.ones(c,device=D)); torch.cuda.synchronize(); print('new s',time.time()-t); lam=torch.tensor([.003,.3],device=D)[None,:,None].expand(c,-1,G); X=s.solve(H,gg,lam); torch.cuda.synchronize(); print('new with solve s',time.time()-t); dE,dO=s.predict(X)
for i in range(c):
    A1=A[i].clone(); A1[0,:70]=0.
    J,O=jac(A1,h[i],sat[i],G,g); ok=s.ws.view(W,10,42)[:,:,0]; H1,g1=normal(J,O,e[i],o[i],ok,h[i],2.); print('H rel diff',float((H[i]-H1).norm()/H1.norm()),'g',float((gg[i]-g1).norm()/g1.norm()))
    x=X[i].flatten(1); print('dE',float((torch.einsum('wjn,ln->lwj',J,x)-dE[i]).norm()/dE[i].norm()),'dO',float((torch.einsum('wjn,ln->lwj',O,x)-dO[i]).norm()/dO[i].norm()))
t=time.time(); A=A.repeat(4,1,1,1); s.build(A,h.repeat(4,1,1),sat.repeat(4,1,1)); H,gg=s.normal(e.repeat(4,1,1),o.repeat(4,1,1),torch.ones(8,device=D),torch.ones(8,device=D)); X=s.solve(H,gg,lam.repeat(4,1,1)); torch.cuda.synchronize(); print('8 motions, 2 dampings, s',time.time()-t,'memory GB',torch.cuda.max_memory_allocated()/1e9)