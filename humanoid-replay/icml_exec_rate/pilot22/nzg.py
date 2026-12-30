"""noise covariance per part of the edit: E[q q'] / s2(c) = sum_g |x_g|^2 C_g, g = (root, legs, upper body) x knot. usage: nzg.py rd_dir net_all c2.pt out"""
import sys,glob; sys.path[:0]=['/data/private/user8/opensource/icml_exec_rate/pilot22','/data/private/user8/opensource/icml_exec_rate/pilot20']; import torch
A_=sys.argv; sys.argv=['x','r','n','o']; from rn import loadnet; from chan2 import Head2,stats; sys.argv=A_
D='cuda:0'; rd,netf,cf,out=sys.argv[1:5]; net=loadnet(netf); CH=torch.load(cf); H=Head2(CH['C']).to(D); H.load_state_dict(CH['head']); H.eval(); Cw=CH['Cw'].to(D).float()
part=torch.zeros(35,dtype=torch.long); part[6:18]=1; part[18:]=2; gid=(torch.arange(4)[:,None]*3+part[None]).flatten().to(D); G=12; O=torch.nn.functional.one_hot(gid,G).float()
F=0;R=0;n=0
with torch.no_grad():
    for f in sorted(glob.glob(rd+'/*.pt')):
        z=torch.load(f); te=(z[3]//100)%20==7
        for c,x,e in zip(z[0][te].split(256),z[1][te].split(256),z[2][te].split(256)):
            c=c.to(D); x=x.to(D).float()[:,1:]; e=e.to(D).float()/30; A=net(c)/30; s2,rh,ga=H(c,stats(A,e[:,0],Cw)); q=e[:,1:]-e[:,:1]-x@A; nx=x.square().sum(2); q=q/(s2[:,None,None].sqrt()*nx.sqrt()[:,:,None]); f_=(x.square()@O)/nx[:,:,None] # shares
            q=q.reshape(-1,420); f_=f_.reshape(-1,G); F=F+f_.double().T@f_.double(); R=R+torch.einsum('ng,na,nb->gab',f_,q,q).double(); n+=len(q)
lam=1e-3*F.diagonal().mean(); Cg=torch.linalg.solve(F+lam*torch.eye(G,device=D),R.flatten(1)).view(G,420,420); l,V=torch.linalg.eigh(Cg); print('negative share of trace',[round(float(-a.clamp(max=0).sum()/a.abs().sum()),2) for a in l]); Cg=(V*l.clamp(min=0)[:,None])@V.transpose(1,2); w=O.mean(0).double(); tr=Cg.diagonal(dim1=1,dim2=2).sum(1); 
tr0=torch.linalg.solve(F+lam*torch.eye(G,device=D),R.diagonal(dim1=1,dim2=2).sum(1)); Cg=Cg*(tr0.clamp(min=0)/tr)[:,None,None]; Cg=Cg/float((w*tr0.clamp(min=0)).sum()); print('draws',n,'noise power per unit of edit, root legs upper, by knot:',[[round(float(v),2) for v in r] for r in (tr0/(w*tr0).sum()).view(4,3)]); CH['Cg']=Cg.float().cpu(); CH['gid']=gid.cpu(); torch.save(CH,out); print('JOB_OK')
