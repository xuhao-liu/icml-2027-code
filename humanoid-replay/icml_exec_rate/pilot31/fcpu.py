"""runs a script of this folder on processor cores only: physics in C MuJoCo (cstep.so), the policy, the observations and the editor in torch on the CPU.
usage: CUDA_VISIBLE_DEVICES= FT=threads for physics, TT=threads for torch: python fcpu.py script.py args...
The sources stay as they are: an import hook replaces the device name while loading, and the simulator class gets a constructor without MuJoCo Warp."""
import sys,os,time,ctypes,importlib.abc,importlib.util,numpy as np
os.environ.setdefault('OMP_WAIT_POLICY','active'); FT=int(os.environ.get('FT','8')); TT=int(os.environ.get('TT','8'))
import torch; torch.set_num_threads(TT); torch.set_grad_enabled(False)
HERE='/data/private/user8/opensource/icml_exec_rate/'; ENV_='/home/user8/borderline_run_storage/rejoin_learn_20261222/'
torch.cuda.synchronize=lambda *a:None; torch.cuda.empty_cache=lambda:None; torch.cuda.set_per_process_memory_fraction=lambda *a:None
def src(p):
    s=open(p).read(); return s.replace("'cuda:0'","'cpu'").replace("'cuda'","'cpu'")
class Load(importlib.abc.Loader):
    def __init__(s,p): s.p=p
    def create_module(s,spec): return None
    def exec_module(s,m):
        exec(compile(src(s.p),s.p,'exec'),m.__dict__)
        if m.__name__=='env': patch(m)
        if m.__name__=='hg': patch_h(m)
        if m.__name__=='ttc4': patch_t(m)
class Find(importlib.abc.MetaPathFinder):
    def find_spec(s,name,path,target=None):
        if '.' in name: return None
        for d in sys.path:
            p=os.path.join(d or '.',name+'.py')
            if os.path.isfile(p):
                p=os.path.abspath(p)
                if p.startswith(HERE) or p.startswith(ENV_): return importlib.util.spec_from_loader(name,Load(p),origin=p)
                return None
        return None
sys.meta_path.insert(0,Find())
PL={}; TM=dict(phys=0.,net=0.,obs=0.)
if os.environ.get('PLANT'):
    sys.path.insert(0,HERE+'pilot31'); import plant; PL=plant.P
lib=ctypes.CDLL(HERE+'pilot31/cstep.so'); MD={}
def model(E):
    if 'm' not in MD:
        import mujoco as mj
        m=mj.MjModel.from_xml_path(E.XML); m.opt.timestep=.001; ds=[mj.MjData(m) for _ in range(FT)]; MD.update(m=m,ds=ds,a=(ctypes.c_void_p*FT)(*[d._address for d in ds]))
    return MD
P=lambda a:None if a is None else a.ctypes.data_as(ctypes.POINTER(ctypes.c_double))
def physics(hg):
    def f(s,act):
        t0=time.perf_counter(); M=model(s.EM); n=len(act); old,s.last=s.last,act; g=(lambda a:a*s.scale+s.default) if hg else (lambda a:(a*s.scale+s.default)[:,s.inv]); d=lambda x:np.ascontiguousarray(x.numpy(),dtype=np.float64)
        if not hasattr(s,'_kp'): s._kp=d(s.kp*PL.get('kp',1)); s._kd=d(s.kd*PL.get('kd',1)); s._tq=d(s.tq) if hg else None
        q,v,w,tg,to=d(s.qp).copy(),d(s.qv).copy(),d(s.wsa).copy(),d(g(act)),d(g(old)); ctypes.c_int
        lib.steps(ctypes.c_void_p(M['m']._address),M['a'],min(FT,n),n,5,4,int(PL.get('lat',0)),P(q),P(v),P(w),P(tg),P(to),P(s._kp),P(s._kd),P(s._tq))
        s.qp[:]=torch.from_numpy(q); s.qv[:]=torch.from_numpy(v); s.wsa[:]=torch.from_numpy(w); TM['phys']+=time.perf_counter()-t0
    return f
def patch(E):
    if PL: plant.apply(E)
    def init(s,n,dev='cpu',motions='train.npz',seed=0,noise=.012,lim=None,net=None,horizon=1000):
        s.EM=E; s.n,s.dev,s.noise,s.H=n,dev,noise,horizon; z=np.load(E.O+'env.npz'); t=lambda a,d=torch.float32:torch.tensor(np.array(a),device=dev,dtype=d); s.fk=E.FK(z,dev); s.perm,s.inv=t(z['perm'],torch.long),t(z['inv'],torch.long); s.scale,s.default,s.kp,s.kd=[t(z[k]) for k in('scale','default','kp','kd')]
        s.net=net or NET.setdefault('v2',V2c(dev)) if os.environ.get('TRK')!='h' else None; s.M=E.Motions(motions,s.fk,dev,lim); s.g=torch.Generator(device=dev).manual_seed(seed); s.sixty=torch.arange(1,6,device=dev); nv=35
        s.qp=torch.zeros(n,36); s.qv=torch.zeros(n,nv); s.wsa=torch.zeros(n,nv); s.ctrl=torch.zeros(n,29); s.m=torch.zeros(n,dtype=torch.long); s.t=torch.zeros_like(s.m); s.age=torch.zeros_like(s.m); s.w=torch.zeros(n,2); s.last=torch.zeros(n,29); s.prev=torch.zeros(n,2,29); s.fresh0=torch.ones(n,dtype=torch.bool); s.E0r=torch.eye(3).repeat(n,14,1,1); s.E0p=torch.zeros(n,14,3)
        class Z:
            def reset(s,C,i): pass
        if s.net is None: s.net=Z(); s.C={}; s.CT={}
        else: s.C=s.net.fresh(n); s.CT=s.net.fresh(n)
    E.Env.__init__=init; E.Env.physics=physics(False)
def patch_h(m): m.HEnv.physics=physics(True)
NET={}
def V2c(dev):
    from v2net import V2
    class N(V2):
        """the same network for a handful of robots: weights laid out for plain products, the two experts of a robot one after the other"""
        def __init__(s,dev):
            super().__init__(dev); w=s.w; F=torch.nn.functional; s.T={k:w[k+'.weight'].T.contiguous() for k in ('obs_embed.0','obs_embed.2','router_obs_embed.0','router_obs_embed.2','action_mu_head.0','action_mu_head.2')}; s.nm=(w['obs_normalizer._mean'],1/w['onnx::Div_565']); s.hT=s.half.transpose(1,2); s.dT=s.down.transpose(1,2)
        def forward(s,obs,C,feat=False):
            w=s.w; n=len(obs); silu=torch.nn.functional.silu; rms=lambda x:x*torch.rsqrt((x*x).mean(-1,keepdim=True)+1e-6); lin=lambda x,k:torch.addmm(w[k+'.bias'],x,s.T[k])
            x=((obs-s.nm[0])*s.nm[1]).clamp_(-10,10); h=lin(silu(lin(x,'obs_embed.0')),'obs_embed.2'); r=lin(silu(lin(x[:,s.idx],'router_obs_embed.0')),'router_obs_embed.2')
            z=rms(h)*w['layers.0.norm1.weight']; q=rms((z@w['onnx::MatMul_570']).view(n,8,64))*w['layers.0.attn.q_norm.weight']; kv=(z@w['onnx::MatMul_576']).view(n,2,4,64); k=rms(kv[:,0])*w['layers.0.attn.k_norm.weight']; t=C['t']; co,si=s.cos[t][:,None],s.sin[t][:,None]
            ro=lambda a:a*co+torch.cat((-a[...,32:],a[...,:32]),-1)*si; q,k=ro(q),ro(k); a=torch.arange(n); C['k'][a,t%32]=k; C['v'][a,t%32]=kv[:,1]; valid=torch.arange(32)[None]<(t+1).clamp(max=32)[:,None]
            K=C['k'].transpose(1,2); V=C['v'].transpose(1,2); at=(q.view(n,4,2,64)@K.transpose(2,3))/8.; at=at.masked_fill_(~valid[:,None,None],-3.4e38).softmax(-1); o=(at@V).reshape(n,8,64)*torch.sigmoid(z@w['onnx::MatMul_639'])[...,None]; h=h+o.reshape(n,512)@w['onnx::MatMul_644']; C['t']=t+1
            z=rms(h)*w['layers.0.norm2.weight']; u=z@w['onnx::MatMul_645']+w['layers.0.shared_experts.gate_up_proj.bias']; g=(silu(u[:,:256])*u[:,256:])@w['onnx::MatMul_646']+w['layers.0.shared_experts.down_proj.bias']
            lo=(r@w['onnx::MatMul_647']); e=lo.topk(2,-1).indices; p=lo.softmax(-1).gather(-1,e); p=p/p.sum(-1,keepdim=True).clamp(min=1e-20); f=e.reshape(-1); fl=f.tolist(); u=torch.stack([torch.mv(s.hT[j],z[i//2]) for i,j in enumerate(fl)]); u=silu(u[:,:256])*u[:,256:]; y=torch.stack([torch.mv(s.dT[j],u[i]) for i,j in enumerate(fl)]).view(n,2,512); m=(y*p[...,None]).sum(1)
            f=rms(h+g+m)*w['norm_f.weight']; act=lin(silu(lin(f,'action_mu_head.0')),'action_mu_head.2'); return (act,f) if feat else act
    class M(N):
        """the same network in C (cnet.c), one thread per robot"""
        def __init__(s,dev):
            super().__init__(dev); w=s.w; L='layers.0.'; tr=lambda k:w['onnx::MatMul_%d'%k].T.contiguous(); lin=lambda k:[w[k+'.weight'],w[k+'.bias']]
            s.ar=[w['obs_normalizer._mean'].flatten(),(1/w['onnx::Div_565']).flatten()]+lin('obs_embed.0')+lin('obs_embed.2')+lin('router_obs_embed.0')+lin('router_obs_embed.2')+[w[L+'norm1.weight'],tr(570),w[L+'attn.q_norm.weight'],tr(576),w[L+'attn.k_norm.weight'],tr(639),tr(644),w[L+'norm2.weight'],tr(645),w[L+'shared_experts.gate_up_proj.bias'],tr(646),w[L+'shared_experts.down_proj.bias'],tr(647),s.half,s.down,w['norm_f.weight']]+lin('action_mu_head.0')+lin('action_mu_head.2')+[s.cos,s.sin]
            s.ar=[a.contiguous().float() for a in s.ar]; s.pp=(ctypes.c_void_p*len(s.ar))(*[a.data_ptr() for a in s.ar]); s.ix=s.idx.contiguous(); s.lib=ctypes.CDLL(HERE+'pilot31/cnet.so')
        def forward(s,obs,C,feat=False):
            n=len(obs); o=obs.contiguous(); y=torch.empty(n,29); C['k'],C['v']=C['k'].contiguous(),C['v'].contiguous(); v=lambda a:ctypes.c_void_p(a.data_ptr()); s.lib.net(min(FT,n),n,s.pp,v(s.ix),v(o),v(C['k']),v(C['v']),v(C['t']),v(y)); return y
    return N(dev) if os.environ.get('TN') else M(dev)
def patch_t(m):
    """the replay loop without the per-step cost, which the editor does not use"""
    D='cpu'; Mot=m.Mot
    def run(s,cmd,ref,H,S=None,i=None,fresh=None,keep=0,noise=0.):
        e=s.e; n=s.n; ids=torch.arange(n); e.M=Mot(cmd,s.fk,D); e.reset(ids,torch.zeros(n,dtype=torch.long),ids); dq=torch.cat(((ref[:,1,:3]-ref[:,0,:3])*50,torch.zeros(n,3),(ref[:,1,7:]-ref[:,0,7:])*50),1); q0,v0=ref[:,0].clone(),dq
        if S is not None: s.put(S,i)
        f=torch.ones(n,dtype=torch.bool) if fresh is None else fresh; e.qp[f]=q0[f]; e.qv[f]=v0[f]; e.wsa[f]=0.; e.last[f]=0.
        if fresh is not None and f.any(): e.net.reset(e.C,torch.nonzero(f)[:,0])
        if noise: e.qp[:,7:]+=noise*torch.randn(n,29,generator=s.g)
        K=None; X=torch.empty(n,H,36)
        for t in range(H):
            t0=time.perf_counter(); e.sense(); b=e.base(); t1=time.perf_counter(); a=e.net(b,e.C); t2=time.perf_counter(); e.physics(a); e.t+=1; X[:,t]=torch.nan_to_num(e.qp,nan=9.,posinf=9.,neginf=-9.); TM['obs']+=t1-t0; TM['net']+=t2-t1
            if t+1==keep: K=s.state()
        s.steps+=H; return torch.zeros(n,H),K,X
    m.TTC.run=run
if __name__=='__main__':
    f=sys.argv[1]; sys.argv=sys.argv[1:]; sys.path.insert(0,os.path.dirname(os.path.abspath(f))); t=time.time()
    try: exec(compile(src(f),f,'exec'),dict(__name__='__main__',__file__=f))
    finally: print('fcpu',{k:round(v,2) for k,v in TM.items()},'wall',round(time.time()-t,1),flush=True)