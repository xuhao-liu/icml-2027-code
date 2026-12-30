"""linear proposal: usage ridge.py out lambda. predict(z,Q) -> knots"""
import sys; sys.path[:0]=['/data/private/user8/opensource/icml_exec_rate/pilot10','/data/private/user8/opensource/icml_exec_rate/pilot19']; import net as NN,torch,glob,numpy as np
OFF=(-4,-2,-1,0,1,2,3,5)
def ctx(Q,mu,sg,K):
    X=((NN.tokens(Q,K).to(mu)-mu)/sg).clamp(-8,8); Xp=torch.nn.functional.pad(X,(0,0,5,5)); C=torch.cat([Xp[:,5+d:5+d+K] for d in OFF],-1); C=C.view(len(Q),K,8,20,68)[:,:,:,::5].flatten(2); return torch.cat((C,torch.ones(*C.shape[:2],1,device=C.device)),-1)
def predict(z,Q,scale=1.): K=Q.shape[1]//10+1; d=Q.device; y=ctx(Q,z['mu'].to(d),z['sg'].to(d),K)@z['W'].to(d); return NN.decode(scale*y,Q)
if __name__=='__main__':
    D='cuda:0'; Q,U,I=NN.load(sorted(glob.glob('data/[0-9]*[0-9].npz'))); X=NN.tokens(Q,41); mu,sg=X.flatten(0,1).mean(0).to(D),X.flatten(0,1).std(0).clamp(min=.05).to(D); Y=NN.encode(U,Q).to(D); n=0; G=H=0.
    for a in range(0,len(Q),200): A=ctx(Q[a:a+200].to(D),mu,sg,41).flatten(0,1); G=G+A.T@A; H=H+A.T@Y[a:a+200].flatten(0,1)
    W=torch.linalg.solve(G+float(sys.argv[2])*torch.eye(len(G),device=D),H); torch.save(dict(W=W.cpu(),mu=mu.cpu(),sg=sg.cpu(),n=len(Q)),sys.argv[1]); print('segments',len(Q))
