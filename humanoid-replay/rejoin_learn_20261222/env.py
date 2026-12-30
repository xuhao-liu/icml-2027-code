"""Batched G1 tracking with the frozen HoloMotion v2.0 on MuJoCo Warp: 1 ms physics, 4 ms PD, 20 ms policy, H model. Mirrors transfer/trk.V2."""
import torch,numpy as np,mujoco as mj,warp as wp,mujoco_warp as mjw
from v2net import V2
XML='/data/private/user8/opensource/mimic/third_party/Humanoid-GPT/storage/assets/unitree_g1_5010/scene_mjx_track.xml'; O='/home/user8/borderline_run_storage/rejoin_learn_20261222/'
HI=[0,3,6,10,13]
def q2m(q):
    w,x,y,z=q.unbind(-1); return torch.stack([1-2*(y*y+z*z),2*(x*y-w*z),2*(x*z+w*y),2*(x*y+w*z),1-2*(x*x+z*z),2*(y*z-w*x),2*(x*z-w*y),2*(y*z+w*x),1-2*(x*x+y*y)],-1).view(*q.shape[:-1],3,3)
class FK:
    def __init__(s,z,dev):
        t=lambda a,d=torch.float32:torch.tensor(np.array(a),device=dev,dtype=d); s.pos,s.axis=t(z['pos']),t(z['axis']); s.Rq=q2m(t(z['quat'])); body=[int(b) for b in z['body']]; par=[int(p) for p in z['par']]; s.nb=31; dep={1:0}; s.lev=[]
        for b,p in zip(body,par): dep[b]=dep[p]+1
        for k in range(1,max(dep.values())+1): J=[i for i,b in enumerate(body) if dep[b]==k]; s.lev.append((t(J,torch.long),t([body[i] for i in J],torch.long),t([par[i] for i in J],torch.long)))
        a=s.axis; K=torch.zeros(29,3,3,device=dev); K[:,0,1]=-a[:,2];K[:,0,2]=a[:,1];K[:,1,0]=a[:,2];K[:,1,2]=-a[:,0];K[:,2,0]=-a[:,1];K[:,2,1]=a[:,0]; s.K=K; s.K2=K@K; s.I=torch.eye(3,device=dev); s.kpt=t(z['kpt'],torch.long)
    def __call__(s,dof,p0=None,R0=None):
        n=len(dof); P=torch.zeros(n,s.nb,3,device=dof.device); R=torch.zeros(n,s.nb,3,3,device=dof.device); R[:,1]=s.I if R0 is None else R0
        if p0 is not None: P[:,1]=p0
        J=s.I+torch.sin(dof)[...,None,None]*s.K+(1-torch.cos(dof))[...,None,None]*s.K2; J=s.Rq@J
        for i,b,p in s.lev: P[:,b]=P[:,p]+(R[:,p]@s.pos[i][...,None])[...,0]; R[:,b]=R[:,p]@J[:,i]
        return P[:,s.kpt],R[:,s.kpt]
class Motions:
    def __init__(s,f,fk,dev,lim=None):
        z=np.load(O+f); n=z['n'][:lim]; q=torch.tensor(z['q'][:n.sum()],device=dev); s.q=q; s.n=torch.tensor(n,device=dev).long(); s.s=s.n.cumsum(0)-s.n; P=[];R=[]
        for b in range(0,len(q),200000): a=q[b:b+200000]; p,r=fk(a[:,7:],None,q2m(a[:,3:7])); P.append(p); R.append(torch.cat((r[...,0],r[...,2]),-1))
        s.p=torch.cat(P); s.r=torch.cat(R); s.z=z
        v=torch.zeros(len(q),6,device=dev); same=torch.ones(len(q),dtype=torch.bool,device=dev); same[s.s+s.n-1]=False; k=torch.nonzero(same)[:,0]; v[k,:3]=(q[k+1,:3]-q[k,:3])*50; A,B=q2m(q[k,3:7]),q2m(q[k+1,3:7]); W=A.transpose(1,2)@B; v[k,3:]=torch.stack((W[:,2,1]-W[:,1,2],W[:,0,2]-W[:,2,0],W[:,1,0]-W[:,0,1]),-1)*25; e=s.s+s.n-1; v[e]=v[(e-1).clamp(min=0)]; s.v=v; dq=torch.zeros(len(q),29,device=dev); dq[k]=(q[k+1,7:]-q[k,7:])*50; s.dq=dq
class Env:
    def __init__(s,n,dev='cuda:0',motions='train.npz',seed=0,noise=.012,lim=None,net=None,horizon=1000):
        wp.config.quiet=True; wp.init(); torch.cuda.set_stream(wp.stream_to_torch(wp.get_stream(dev))); s.n,s.dev,s.noise,s.H=n,dev,noise,horizon; z=np.load(O+'env.npz'); t=lambda a,d=torch.float32:torch.tensor(np.array(a),device=dev,dtype=d); s.fk=FK(z,dev); s.perm,s.inv=t(z['perm'],torch.long),t(z['inv'],torch.long); s.scale,s.default,s.kp,s.kd=[t(z[k]) for k in('scale','default','kp','kd')]; s.net=net or V2(dev); s.M=Motions(motions,s.fk,dev,lim); s.g=torch.Generator(device=dev).manual_seed(seed); s.sixty=torch.arange(1,6,device=dev)
        m=mj.MjModel.from_xml_path(XML); m.opt.timestep=.001; d=mj.MjData(m); mj.mj_forward(m,d); wp.set_device(dev); s.wm=mjw.put_model(m); s.wm.opt.warn_overflow&=~(mjw.OverflowType.ITERATIONS|mjw.OverflowType.LS_ITERATIONS); s.wd=mjw.put_data(m,d,nworld=n,nconmax=64,njmax=256)
        with wp.ScopedCapture() as cap:
            for _ in range(4): mjw.step(s.wm,s.wd)
        s.graph=cap.graph; T=lambda a:wp.to_torch(a); s.qp,s.qv,s.ctrl,s.wsa=T(s.wd.qpos),T(s.wd.qvel),T(s.wd.ctrl),T(s.wd.qacc_warmstart); s.m=torch.zeros(n,dtype=torch.long,device=dev); s.t=torch.zeros_like(s.m); s.age=torch.zeros_like(s.m); s.w=torch.zeros(n,2,device=dev); s.last=torch.zeros(n,29,device=dev); s.prev=torch.zeros(n,2,29,device=dev); s.fresh0=torch.ones(n,dtype=torch.bool,device=dev); s.E0r=torch.eye(3,device=dev).repeat(n,14,1,1); s.E0p=torch.zeros(n,14,3,device=dev); s.C=s.net.fresh(n); s.CT=s.net.fresh(n)
    def at(s,k): return s.M.s[s.m]+torch.minimum(s.t+k,s.M.n[s.m]-1)
    def reset(s,i,start=None,m=None):
        n=len(i); r=lambda *a:torch.rand(*a,device=s.dev,generator=s.g)
        if m is None: m=torch.multinomial(s.M.n.float(),n,replacement=True,generator=s.g); zero=r(n)<.2; start=torch.where(zero,0,(r(n)*(s.M.n[m]-100).clamp(min=1)).long())
        s.m[i]=m; s.t[i]=start; s.age[i]=0; s.w[i]=0; s.last[i]=0; s.prev[i]=0; s.fresh0[i]=True; k=s.M.s[m]+start; q=s.M.q[k].clone(); v=torch.cat((s.M.v[k],s.M.dq[k]),1); v[start==0]=0
        if s.train: far=(r(n)<.3)&(start>0); a=r(n)*6.2832; d=r(n)*.4*far; q[:,0]+=d*torch.cos(a); q[:,1]+=d*torch.sin(a)
        s.qp[i]=q; s.qv[i]=v; s.wsa[i]=0; s.ctrl[i]=0; s.net.reset(s.C,i); s.net.reset(s.CT,i)
    train=True
    def base(s,shift=None):
        k0=s.at(0); fut=s.at(s.sixty[:,None]).T; cur=s.M.q[k0]; A=q2m(s.qp[:,3:7]); At=A.transpose(1,2); P=s.M.p[fut]+(s.M.q[fut][:,:,None,:3]-cur[:,None,None,:3])
        if shift is not None: P=P.clone(); P[...,:2]+=(.02*s.sixty)[None,:,None,None]*shift[:,None,None]
        r=s.M.r[fut]; p=torch.einsum('nij,nklj->nkli',At,P); a=torch.einsum('nij,nklj->nkli',At,r[...,:3]); b=torch.einsum('nij,nklj->nkli',At,r[...,3:]); now,body=s.now; c=torch.cross(b,a,dim=-1); Rr=torch.stack((a,c,b),-1); rel=Rr@body[:,None].transpose(-1,-2); n=s.n; o=torch.empty(n,1378,device=s.dev); o[:,:3]=-At[:,:,2]; o[:,3:6]=s.qv[:,3:6]; o[:,6:35]=s.qp[:,7:][:,s.perm]-s.default; o[:,35:64]=s.qv[:,6:][:,s.perm]; o[:,64:93]=s.last; o[:,93]=cur[:,2]; o[:,94:113]=1.; o[:,113:323]=p.reshape(n,-1); o[:,323:533]=(p-now[:,None]).reshape(n,-1); o[:,533:953]=torch.cat((a,b),-1).reshape(n,-1); o[:,953:1373]=torch.cat((rel[...,0],rel[...,2]),-1).reshape(n,-1); o[:,1373:]=s.sixty.float(); return o
    def sense(s): s.now=s.fk(s.qp[:,7:]); s.err=s.M.q[s.at(0)][:,:2]-s.qp[:,:2]; s.est=s.err-s.w
    def edit(s,kv=1.5,cap=.3): e=s.est; n=e.norm(dim=1,keepdim=True); return torch.minimum(kv*n,torch.full_like(n,cap))*e/n.clamp(min=1e-9)
    def physics(s,act):
        s.last=act; tgt=(act*s.scale+s.default)[:,s.inv]
        for _ in range(5): s.ctrl[:]=s.kp*(tgt-s.qp[:,7:])-s.kd*s.qv[:,6:]; wp.capture_launch(s.graph)
    def compare(s,keep=False):
        """state after control t against reference t: errors used for reward, termination and scoring"""
        k=s.at(0); ref=s.M.q[k]; R=q2m(s.qp[:,3:7]); Rr=q2m(ref[:,3:7]); nav=lambda R:torch.nn.functional.normalize(torch.stack((R[:,0,0],R[:,1,0]),-1),dim=-1); h,hr=nav(R),nav(Rr); now,RB=s.fk(s.qp[:,7:],None,R); rp=s.M.p[k]; un=lambda p,h:torch.stack((p[...,0]*h[:,None,0]+p[...,1]*h[:,None,1],-p[...,0]*h[:,None,1]+p[...,1]*h[:,None,0],p[...,2]),-1); a,b=un(now,h),un(rp,hr); r6=s.M.r[k]; x3,z3=r6[...,:3],r6[...,3:]; RF=torch.stack((x3,torch.cross(z3,x3,dim=-1),z3),-1); N=lambda h:torch.stack((torch.stack((h[:,0],-h[:,1],0*h[:,0]),-1),torch.stack((h[:,1],h[:,0],0*h[:,0]),-1),torch.stack((0*h[:,0],0*h[:,0],0*h[:,0]+1),-1)),1); Ab=N(h).transpose(1,2)[:,None]@RB; Af=N(hr).transpose(1,2)[:,None]@RF; pb=a+0.; pb[...,2]+=s.qp[:,2:3]; pf=b+0.; pf[...,2]+=ref[:,2:3]; Er=Ab.transpose(-1,-2)@Af; Ep=(Ab.transpose(-1,-2)@(pf-pb)[...,None])[...,0]
        new=s.fresh0[:,None]
        if keep: s.E0r=torch.where(new[...,None,None],Er,s.E0r); s.E0p=torch.where(new[...,None],Ep,s.E0p); s.fresh0=torch.zeros_like(s.fresh0)
        Dr=Er@s.E0r.transpose(-1,-2); z=(Ep-(Dr@s.E0p[...,None])[...,0])[...,2]; ang=torch.acos(((Dr[:,0].diagonal(dim1=-2,dim2=-1).sum(-1)-1)/2).clamp(-1,1)); tilt=torch.acos((R[:,2]*Rr[:,2]).sum(-1).clamp(-1,1)); yaw=torch.atan2(h[:,1]*hr[:,0]-h[:,0]*hr[:,1],(h*hr).sum(-1)); xy=s.qp[:,:2]-ref[:,:2]; bad=~torch.isfinite(s.qp).all(1)|~torch.isfinite(s.qv).all(1); return dict(xy=xy.norm(dim=1),joint=(s.qp[:,7:]-ref[:,7:]),body=(a-b).norm(dim=-1).mean(1),tilt=tilt,yaw=yaw,done=(z[:,HI].abs()>.25).any(1)|(ang>1.)|bad,vel=s.qv[:,:2]-s.M.v[k][:,:2])
if __name__=='__main__':
    import time
    z=np.load(O+'env.npz'); net=V2('cuda:0'); n=len(z['fo']); e=Env(n,motions='ht640.npz',lim=1,net=net); T=lambda a:torch.tensor(np.array(a),device='cuda:0',dtype=torch.float32); ref=T(z['fref']); M=e.M; M.q=ref; M.n=torch.tensor([len(ref)],device='cuda:0'); M.s=torch.zeros(1,dtype=torch.long,device='cuda:0'); p,r=e.fk(ref[:,7:],None,q2m(ref[:,3:7])); M.p=p; M.r=torch.cat((r[...,0],r[...,2]),-1); e.t=torch.arange(n,device='cuda:0'); e.qp[:]=T(z['fq']); e.qv[:]=T(z['fv']); e.last=T(z['fl']); e.sense(); u=T(z['fu'])[None]*(torch.arange(n,device='cuda:0')%2)[:,None]; o=e.base(u); D=(o-T(z['fo'])).abs(); print('observation max difference vs CPU',float(D.max()),'at',int(D.max(0).values.argmax()))
