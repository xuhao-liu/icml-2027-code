"""physics in C MuJoCo on CPU threads instead of MuJoCo Warp: env CPU=number of threads. The policy, the observations and the editor stay as they are.
Import before any TTC is built: cpu.apply(env module). Works together with plant.py (which patches the model file and the actuation)."""
import os,types,numpy as np,torch
N=int(os.environ.get('CPU','0'))
def apply(E):
    if not N or getattr(E,'_cpu',False): return
    import mujoco as mj
    from mujoco import rollout
    E._cpu=True; pool=rollout.Rollout(nthread=N); model={}; PL={}
    if os.environ.get('PLANT'): import plant; PL=plant.P
    def get():
        if 'm' not in model: m=E.mj.MjModel.from_xml_path(E.XML); m.opt.timestep=.001; model['m']=m; model['d']=[mj.MjData(m) for _ in range(N)]
        return model['m'],model['d']
    def patch(cls,hg):
        def physics(s,act):
            m,d=get(); old,s.last=s.last,act; f=(lambda a:a*s.scale+s.default) if hg else (lambda a:(a*s.scale+s.default)[:,s.inv]); l=int(PL.get('lat',0))
            z=torch.cat((s.qp,s.qv,s.wsa,f(act),f(old)),1).double().cpu().numpy(); q,v,w,tg,to=np.split(z,[36,71,106,135],1); kp=(s.kp*PL.get('kp',1)).double().cpu().numpy() if not hasattr(s,'_kp') else s._kp; kd=(s.kd*PL.get('kd',1)).double().cpu().numpy() if not hasattr(s,'_kd') else s._kd; s._kp,s._kd=kp,kd
            if hg and not hasattr(s,'_tq'): s._tq=s.tq.double().cpu().numpy()
            for i in range(5):
                u=kp*((to if i<l else tg)-q[:,7:])-kd*v[:,6:]
                if hg: u=np.clip(u,-s._tq,s._tq)
                x=np.concatenate((np.zeros((len(q),1)),q,v),1); X,_=pool.rollout(m,d,x,np.repeat(u[:,None],4,1),initial_warmstart=w,skip_checks=False); q,v=X[:,-1,1:37],X[:,-1,37:72]
                w=w  # the warm start only speeds the solver up; it is taken from the last control step
            s.qp[:]=torch.from_numpy(q.astype('f')).to(s.dev); s.qv[:]=torch.from_numpy(v.astype('f')).to(s.dev)
        cls.physics=physics
    patch(E.Env,False)
    if os.environ.get('TRK')=='h': import hg; patch(hg.HEnv,True)