"""constant response matrices; ordinary regression on the executed edits (ols) or with the random edits as instruments (iv). usage: cm3.py dir evaldir n[,n..|all] out_prefix ridge[,ridge] ols|iv   env RMAX
prints the explained share on held-out windows of evaldir (branches without feedback = the response the editor needs) and of dir"""
import sys,glob,os,torch; A=sys.argv; sys.argv=['x']; from tr2 import *
rm=int(os.environ.get('RMAX','9')); iv=A[6]=='iv'
def load(d,need7=False):
    P=[torch.load(f) for f in sorted(glob.glob(d+'/*.pt'))]; c=P[0][0].shape[1]+P[0][1].shape[1]; k=(2,3,4,5)+((6,) if need7 else ()); return c,[torch.cat([p[i] for p in P]) for i in k]
C,T=load(A[1],iv); f,e,fid,rd=T[:4]; z=T[4] if iv else f; te=(fid%1000)%20==7; g=torch.Generator().manual_seed(0); tr=torch.nonzero(~te&(rd<=rm))[:,0]; tr=tr[torch.randperm(len(tr),generator=g)]
def ho(f,e,fid): t=torch.nonzero((fid%1000)%20==7)[:,0]; t=t[torch.randperm(len(t),generator=torch.Generator().manual_seed(2))][:6000]; return f[t],e[t],(fid//10**6)[t]
E1=ho(f,e,fid); 
if A[2]==A[1]: E0=E1
else: _,Tz=load(A[2]); E0=ho(*Tz[:3])
cen=lambda v:v-v.mean(1,keepdim=True)
def share(a,H):
    q=torch.zeros(3,2,device=D); f_,e_,s_=H
    for i in torch.arange(len(f_)).split(500): x,y=cen(f_[i].to(D).float()),cen(e_[i].to(D).float()); q.index_add_(0,s_[i].to(D),torch.stack(((y-x@a).square().sum((1,2)),y.square().sum((1,2))),1))
    return [round(float(1-u/max(v,1e-9)),3) for u,v in q.tolist()]
for n in A[3].split(','):
    n=len(tr) if n=='all' else int(n); assert n<=len(tr); H=torch.zeros(280,280,device=D,dtype=torch.double); V=torch.zeros(280,420,device=D,dtype=torch.double)
    for i in tr[:n].split(500): x,y,w=cen(f[i].to(D).float()),cen(e[i].to(D).float()),cen(z[i].to(D).float()); s=1/(y.square().sum(2).mean(1)+20.); H+=torch.einsum('n,nka,nkb->ab',s,w,x).double(); V+=torch.einsum('n,nka,nkb->ab',s,w,y).double()
    for r in map(float,A[5].split(',')):
        a=torch.linalg.solve(H+r*H.diagonal().mean()*torch.eye(280,device=D),V).float(); M=RN2(C,1,8); M.A0.data=a.cpu(); M.W1.data*=0; M.W2.data*=0; M.g.bias.data*=0; nm=f'{A[4]}_{n if n<len(tr) else "all"}_{r:g}.pt'; torch.save(dict(net=M.state_dict(),cfg=M.cfg),nm); print(f'{nm:30s} windows {n} runs {f.shape[1]} | explained A/H/L without feedback {share(a,E0)} | same data {share(a,E1)}',flush=True)
print('JOB_OK')
