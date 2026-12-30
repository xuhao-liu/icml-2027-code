"""rival R4: the same channel without context: one response matrix and one noise level for all windows. usage: free.py rd_dir out"""
import sys,glob,torch
D='cuda:0'; H=0;G=0; T=[]
for f in sorted(glob.glob(sys.argv[1]+'/*.pt')):
    z=torch.load(f); ok=(z[3]//100)%20!=7
    for x,e in zip(z[1][ok].split(512),z[2][ok].split(512)): x,e=x.to(D).double()[:,1:],e.to(D).double()/30; d=e[:,1:]-e[:,:1]; H=H+torch.einsum('wna,wnb->ab',x,x); G=G+torch.einsum('wna,wnb->ab',x,d)
A=torch.linalg.solve(H+1e-3*H.diagonal().mean()*torch.eye(140,device=D),G); r=n=v=0
for f in sorted(glob.glob(sys.argv[1]+'/*.pt')):
    z=torch.load(f); ok=(z[3]//100)%20==7
    for x,e in zip(z[1][ok].split(512),z[2][ok].split(512)): x,e=x.to(D).double()[:,1:],e.to(D).double()/30; d=e[:,1:]-e[:,:1]; q=d-x@A; r+=float((q.square().sum(2)/x.square().sum(2)).mean(1).sum()); n+=len(x)
torch.save(dict(A=A.float().cpu(),s2=r/n),sys.argv[2]); print('noise per unit cm^2',1e4*r/n,'JOB_OK')
