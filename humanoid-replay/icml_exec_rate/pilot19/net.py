"""proposal network: reference motion around a knot -> Gaussian over the command edit at that knot (5 knots per second)
edits: root xy as INCREMENT between knots in the heading frame of the reference, z, root rotation vector, 29 joints; all in units of the search's start spread SC_"""
import torch,numpy as np,glob,sys,time,math
SC=torch.tensor([.055,.055,.0275]+[.0825]*3+[.1375]*29); KN=10; FW=20
def q2m(q): w,x,y,z=q.unbind(-1); return torch.stack([1-2*(y*y+z*z),2*(x*y-w*z),2*(x*z+w*y),2*(x*y+w*z),1-2*(x*x+z*z),2*(y*z-w*x),2*(x*z-w*y),2*(y*z+w*x),1-2*(x*x+y*y)],-1).view(*q.shape[:-1],3,3)
def heading(q): R=q2m(q[...,3:7]); h=R[...,:2,0]; return h/h.norm(dim=-1,keepdim=True).clamp(min=1e-6)
def feats(Q):
    """[m,T,36] -> [m,T,68], unchanged by moving or turning the whole motion"""
    R=q2m(Q[...,3:7]); h=heading(Q); d=lambda x:torch.cat((x[:,1:]-x[:,:-1],(x[:,1:]-x[:,:-1])[:,-1:]),1)*50; v=d(Q[...,:3]); vh=torch.stack((h[...,0]*v[...,0]+h[...,1]*v[...,1],-h[...,1]*v[...,0]+h[...,0]*v[...,1],v[...,2]),-1); Rn=torch.cat((R[:,1:],R[:,-1:]),1); W=R.transpose(-1,-2)@Rn; w=torch.stack((W[...,2,1]-W[...,1,2],W[...,0,2]-W[...,2,0],W[...,1,0]-W[...,0,1]),-1)*25; return torch.cat((Q[...,7:],d(Q[...,7:])*.1,(Q[...,2:3]-.75)*5,R[...,2,:],vh,w*.3),-1)
def tokens(Q,K):
    f=feats(Q); T=f.shape[1]; ix=(torch.arange(K,device=Q.device)[:,None]*KN+torch.arange(-FW//2,FW//2,device=Q.device)).clamp(0,T-1); return f[:,ix].flatten(2)
def encode(U,Q):
    """knots in the search's own form -> training target"""
    K=U.shape[1]; h=heading(Q[:,(torch.arange(K,device=Q.device)*KN).clamp(max=Q.shape[1]-1)]); y=U.clone(); d=U[...,:2]-torch.cat((torch.zeros_like(U[:,:1,:2]),U[:,:-1,:2]),1); y[...,0]=h[...,0]*d[...,0]+h[...,1]*d[...,1]; y[...,1]=-h[...,1]*d[...,0]+h[...,0]*d[...,1]; return y/SC.to(U)
def decode(y,Q):
    K=y.shape[1]; h=heading(Q[:,(torch.arange(K,device=Q.device)*KN).clamp(max=Q.shape[1]-1)]); U=y*SC.to(y); d=torch.stack((h[...,0]*U[...,0]-h[...,1]*U[...,1],h[...,1]*U[...,0]+h[...,0]*U[...,1]),-1); return torch.cat((d.cumsum(1),U[...,2:]),-1)
class Net(torch.nn.Module):
    def __init__(s,d=384,L=6,nh=6,past=10,fut=5):
        super().__init__(); s.past,s.fut=past,fut; s.inp=torch.nn.Sequential(torch.nn.Linear(FW*68,d*2),torch.nn.GELU(),torch.nn.Linear(d*2,d)); s.q=torch.nn.ModuleList(torch.nn.Linear(d,3*d) for _ in range(L)); s.o=torch.nn.ModuleList(torch.nn.Linear(d,d) for _ in range(L)); s.f=torch.nn.ModuleList(torch.nn.Sequential(torch.nn.Linear(d,4*d),torch.nn.GELU(),torch.nn.Dropout(.1),torch.nn.Linear(4*d,d)) for _ in range(L)); s.n=torch.nn.ModuleList(torch.nn.LayerNorm(d) for _ in range(2*L+1)); s.rb=torch.nn.Parameter(torch.zeros(L,nh,past+fut+1)); s.nh=nh; s.head=torch.nn.Linear(d,70); s.register_buffer('mu',torch.zeros(FW*68)); s.register_buffer('sg',torch.ones(FW*68)); torch.nn.init.zeros_(s.head.weight); torch.nn.init.zeros_(s.head.bias)
    def forward(s,x):
        m,K,_=x.shape; h=s.inp(((x-s.mu)/s.sg).clamp(-8,8)); i=torch.arange(K,device=x.device); r=i[None]-i[:,None]; ok=(r>=-s.past)&(r<=s.fut); ri=(r+s.past).clamp(0,s.past+s.fut)
        for l in range(len(s.q)):
            q,k,v=s.q[l](s.n[2*l](h)).view(m,K,3,s.nh,-1).permute(2,0,3,1,4); b=s.rb[l][:,ri].masked_fill(~ok,-1e9); h=h+s.o[l](torch.nn.functional.scaled_dot_product_attention(q,k,v,attn_mask=b.to(q.dtype)[None]).transpose(1,2).reshape(m,K,-1)); h=h+s.f[l](s.n[2*l+1](h))
        y=s.head(s.n[-1](h)); return y[...,:35],y[...,35:].clamp(-5,3)
def load(files):
    Q=[];U=[];I=[]
    for f in files: z=np.load(f); Q.append(z['Q']);U.append(z['U']);I.append(z['id'])
    return torch.tensor(np.concatenate(Q)),torch.tensor(np.concatenate(U)),np.concatenate(I)
def nll(mu,ls,y): return (.5*((y-mu)/ls.exp())**2+ls+.5*math.log(2*math.pi))/math.log(2) # bits per number
