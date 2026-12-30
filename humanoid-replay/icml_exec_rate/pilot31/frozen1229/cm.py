"""constant response matrix from n windows of branch data (16 runs of 60 steps each), written as a network without context dependence. usage: cm.py dir n[,n..] out_prefix ridge[,ridge] ; prints the explained share on held-out files"""
import sys,glob,torch; A=sys.argv; from tr2 import *
P=[torch.load(f) for f in sorted(glob.glob(A[1]+'/*.pt'))]; fid=torch.cat([p[4] for p in P]); f=torch.cat([p[2] for p in P]); e=torch.cat([p[3] for p in P]); C=P[0][0].shape[1]+P[0][1].shape[1]; del P
te=(fid%1000)%20==7; src=fid//10**6; sd=int(A[5]) if len(A)>5 else 0; g=torch.Generator().manual_seed(sd); tr=torch.nonzero(~te)[:,0]; tr=tr[torch.randperm(len(tr),generator=g)]; te=torch.nonzero(te)[:,0]; te=te[torch.randperm(len(te),generator=torch.Generator().manual_seed(2))][:6000]
def bat(i): x,y=f[i].to(D).float(),e[i].to(D).float(); return x-x.mean(1,keepdim=True),y-y.mean(1,keepdim=True)
for n in map(int,A[2].split(',')):
    H=torch.zeros(280,280,device=D,dtype=torch.double); V=torch.zeros(280,420,device=D,dtype=torch.double)
    for i in tr[:n].split(500): x,y=bat(i); s=1/(y.square().sum(2).mean(1)+20.); H+=torch.einsum('n,nka,nkb->ab',s,x,x).double(); V+=torch.einsum('n,nka,nkb->ab',s,x,y).double()
    for rd in map(float,A[4].split(',')):
        a=torch.linalg.solve(H+rd*H.diagonal().mean()*torch.eye(280,device=D),V).float(); q=torch.zeros(3,2,device=D)
        for i in te.split(500): x,y=bat(i); q.index_add_(0,src[i].to(D),torch.stack(((y-x@a).square().sum((1,2)),y.square().sum((1,2))),1))
        M=RN2(C,1,8); M.A0.data=a.cpu(); M.W1.data*=0; M.W2.data*=0; M.g.bias.data*=0; name=f'{A[3]}_{n}_{rd:g}'+(f'_s{sd}' if sd else '')+'.pt'; torch.save(dict(net=M.state_dict(),cfg=M.cfg),name); print(name,'explained A/H/L',[round(float(1-u/v),3) for u,v in q.tolist()],flush=True)
