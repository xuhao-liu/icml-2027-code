import sys; sys.path[:0]=['/data/private/user8/opensource/icml_exec_rate/pilot10']; from net import *
torch.set_num_threads(16); D='cuda:0'
Q,U,I=load(sorted(glob.glob('data/[0-9]*[0-9].npz'))); c=np.array([(int(a)*2654435761)%2**32/2**32 for a in I[:,0]]); va=torch.tensor(c<.15); X=tokens(Q,41).to(D); Y=encode(U,Q).to(D); print('segments',len(Q),'held out',int(va.sum()))
mu,sg=X[~va].flatten(0,1).mean(0),X[~va].flatten(0,1).std(0).clamp(min=.05); X=((X-mu)/sg).clamp(-8,8); m0=Y[~va].mean((0,1)); Z=Y-m0; Xp=torch.nn.functional.pad(X,(0,0,5,5)); C=torch.cat([Xp[:,5+d:5+d+41] for d in (-4,-2,-1,0,1,2,3,5)],-1); C=C.view(len(Q),41,8,20,68)[:,:,:,::5].flatten(2) # 4 frames per knot
A=C[~va].flatten(0,1); B=Z[~va].flatten(0,1); A1=torch.cat((A,torch.ones(len(A),1,device=D)),1); G=A1.T@A1; H=A1.T@B; V=torch.cat((C[va].flatten(0,1),torch.ones(int(va.sum())*41,1,device=D)),1); T=Z[va].flatten(0,1); e0=T.square().mean(0)
for l in (1e2,1e3,1e4,3e4,1e5,1e6): W=torch.linalg.solve(G+l*torch.eye(len(G),device=D),H); r=1-(T-V@W).square().mean(0)/e0; print(f'ridge {l:g}: held-out explained variance xy {float(r[:2].mean()):.4f} z {float(r[2]):.4f} rot {float(r[3:6].mean()):.4f} joints {float(r[6:].mean()):.4f} best joints {[round(float(x),3) for x in r[6:].topk(5).values]}')
z=torch.load('k1_ref.pt'); z2=torch.load('k1.pt') 
