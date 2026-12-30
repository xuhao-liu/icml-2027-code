"""Humanoid-GPT (216 wide release, 136-d input, MLP) in the batched simulator. It sees its own world position (xy residual), unlike HoloMotion v2.0."""
import sys; B='/data/private/user8/opensource/icml_exec_rate/'; sys.path[:0]=[B+'pilot10',B+'pilot11']
from p10 import *; import ttc4,mujoco as mj
class HNet:
    def __init__(s,dev):
        import subprocess,os; f=B+'pilot11/hnet.npz'
        if not os.path.exists(f): subprocess.run([B+'py2',B+'pilot11/dump.py'],check=True,env=dict(os.environ,CUDA_VISIBLE_DEVICES=''))
        z=np.load(f); s.w=[(torch.tensor(z[f'w{i}'],device=dev),torch.tensor(z[f'b{i}'],device=dev)) for i in range(4)]
    def reset(s,C,i): pass
    @torch.no_grad()
    def __call__(s,o,C):
        for i,(w,b) in enumerate(s.w):
            o=o@w.T+b
            if i<3: o=torch.nn.functional.silu(o)
        return o
class HEnv(E.Env):
    def __init__(s,n,dev,**k):
        super().__init__(n,dev,**k); z=np.load(B+'pilot11/ref_h.npz'); t=lambda a:torch.tensor(np.array(a),device=dev,dtype=torch.float32); s.kp,s.kd,s.scale,s.default,s.tq=[t(z[x]) for x in ('kp','kd','act_scale','default','torque')]; s.net=HNet(dev); s.C={}; s.CT={}; s.inv=torch.arange(29,device=dev); m=mj.MjModel.from_xml_path(E.XML); s.mass=t(m.body_mass[1:31]); s.ip=t(m.body_ipos[1:31]); assert abs(float(s.mass.sum())-m.body_mass.sum())<1e-3
    def com(s,q):
        """whole-body centre of mass relative to the pelvis, world axes"""
        F=s.fk; k=F.kpt; F.kpt=torch.arange(1,31,device=s.dev); p,R=F(q[:,7:],None,q2m(q[:,3:7])); F.kpt=k; return ((p+(R@s.ip[None,:,:,None])[...,0])*s.mass[None,:,None]).sum(1)/s.mass.sum()
    def base(s,shift=None):
        k0,k1=s.at(0),s.at(1); r0,r1=s.M.q[k0],s.M.q[k1]; A=q2m(s.qp[:,3:7]); At=A.transpose(1,2); R0,R1=q2m(r0[:,3:7]),q2m(r1[:,3:7]); W=R1@R0.transpose(1,2); an=torch.stack((W[:,2,1]-W[:,1,2],W[:,0,2]-W[:,2,0],W[:,1,0]-W[:,0,1]),-1); c=((W.diagonal(dim1=1,dim2=2).sum(-1)-1)/2).clamp(-1,1); th=torch.acos(c); w=an*(th/(2*torch.sin(th)).clamp(min=1e-6))[:,None]*50; w=torch.where((th<1e-4)[:,None],an*25,w); v=(r1[:,:3]-r0[:,:3])*50
        om=(R1@w[...,None])[...,0]; lin=v+torch.cross(om,s.com(r1),dim=-1); h=torch.nn.functional.normalize(R1[:,:2,0],dim=-1); un=lambda a:torch.stack((a[:,0]*h[:,0]+a[:,1]*h[:,1],-a[:,0]*h[:,1]+a[:,1]*h[:,0],a[:,2]),-1)
        yc,yr=torch.atan2(A[:,1,0],A[:,0,0]),torch.atan2(R0[:,1,0],R0[:,0,0]); y=yr-yc; d=r0[:,:2]-s.qp[:,:2]; C_,S_=torch.cos(yc),torch.sin(yc); return torch.cat((s.qv[:,3:6],-At[:,:,2],s.qp[:,7:]-s.default,s.qv[:,6:],s.last,r1[:,7:]-s.default,r1[:,2:3],-R1.transpose(1,2)[:,:,2],un(om),un(lin),torch.stack((torch.cos(y),torch.sin(y),d[:,0]*C_+d[:,1]*S_,-d[:,0]*S_+d[:,1]*C_),-1)),-1)
    def physics(s,act):
        s.last=act; tgt=act*s.scale+s.default
        for _ in range(5): s.ctrl[:]=(s.kp*(tgt-s.qp[:,7:])-s.kd*s.qv[:,6:]).clamp(-s.tq,s.tq); wp_launch(s.graph)
import warp as wp
def wp_launch(g): wp.capture_launch(g)
def ema(Q,a=.8):
    """the release smooths every reference before use"""
    S=Q.clone()
    for t in range(1,Q.shape[1]): q=Q[:,t].clone(); sg=torch.sign((S[:,t-1,3:7]*q[:,3:7]).sum(-1,keepdim=True)+1e-9); q[:,3:7]*=sg; S[:,t]=S[:,t-1]*a+q*(1-a); S[:,t,3:7]=torch.nn.functional.normalize(S[:,t,3:7],dim=-1)
    return S
class HTTC(ttc4.TTC):
    def __init__(s,n): s.n=n; s.e=HEnv(n,D,motions='val.npz',lim=2); s.e.train=False; s.fk=s.e.fk; s.g=torch.Generator(device=D).manual_seed(0); s.steps=0
if __name__=='__main__':
    z=np.load(B+'pilot11/ref_h.npz'); o=HTTC(599); e=o.e
    for k in range(3):
        r=torch.tensor(z[f'ref{k}'],device=D)[None]; e.M=Mot(r,o.fk,D); ids=torch.arange(599,device=D); e.m[:]=0; e.t=ids.clone(); e.qp[:]=torch.tensor(z[f'x{k}'],device=D).float(); e.qv[:]=torch.tensor(z[f'v{k}'],device=D).float(); a=torch.tensor(z[f'a{k}'],device=D); e.last=torch.cat((torch.zeros(1,29,device=D),a[:-1])); e.sense(); ob=e.base(); O=torch.tensor(z[f'obs{k}'],device=D); d=(ob-O).abs(); print('obs max diff by block',[round(float(x.max()),4) for x in d[2:].split([3,3,29,29,29,29,1,3,3,3,2,2],1)],'action diff',float((e.net(ob,e.C)-a)[2:].abs().max()),flush=True)
    del o; torch.cuda.empty_cache(); o=HTTC(3); Q=torch.tensor(np.stack([z[f'ref{k}'] for k in range(3)]),device=D); cmd=torch.cat((Q,Q[:,-1:].expand(-1,8,-1)),1); _,_,X=o.run(cmd,cmd,598)
    for k in range(3): x=torch.tensor(z[f'x{k}'],device=D).float(); print(k,'xy error cm: original',100*float((x[1:,:2]-Q[k,1:599,:2]).norm(dim=-1).mean()),'port',100*float((X[k,:,:2]-Q[k,1:599,:2]).norm(dim=-1).mean()),'joint rms between them',float((X[k,:,7:]-x[1:,7:]).square().mean().sqrt()))
    print('JOB_OK')