"""a changed robot: env PLANT="load=3,fric=.6,kp=.9,kd=1.1,mass=1.1,arm=1.5,lat=2,com=.02"  (load: kg added to the torso; fric, mass, arm(ature), kp, kd: factors; lat: 4 ms steps by which every new target arrives late; com: m, torso centre of mass moved forward)
The trackers, the references and the learned response are left as they are. Import before any TTC is built."""
import os,types
P={k:float(v) for k,v in (x.split('=') for x in os.environ.get('PLANT','').split(',') if x)}
def apply(E):
    if not P or getattr(E,'_plant',False): return
    import mujoco as mj,numpy as np
    E._plant=True
    def load(f):
        m=mj.MjModel.from_xml_path(f); b=[i for i in range(m.nbody) if 'torso' in m.body(i).name]; assert len(b)==1,b; b=b[0]
        m.body_mass[1:]*=P.get('mass',1); m.body_inertia[1:]*=P.get('mass',1); m.geom_friction[:,0]*=P.get('fric',1); m.pair_friction[:,:2]*=P.get('fric',1); m.dof_armature[6:]*=P.get('arm',1)
        if 'load' in P: f_=1+P['load']/m.body_mass[b]; m.body_mass[b]*=f_; m.body_inertia[b]*=f_
        if 'com' in P: m.body_ipos[b,0]+=P['com']
        mj.mj_setConst(m,mj.MjData(m)); print('plant',P,'total mass',round(float(m.body_mass.sum()),2),flush=True); return m
    E.mj=types.SimpleNamespace(MjModel=types.SimpleNamespace(from_xml_path=load),MjData=mj.MjData,mj_forward=mj.mj_forward)
    i0=E.Env.__init__
    def patch(cls,hg):
        import warp as wp
        def physics(s,act):
            old,s.last=s.last,act; f=(lambda a:a*s.scale+s.default) if hg else (lambda a:(a*s.scale+s.default)[:,s.inv]); tg,to=f(act),f(old); l=int(P.get('lat',0)); kp,kd=s.kp*P.get('kp',1),s.kd*P.get('kd',1)
            for i in range(5):
                u=kp*((to if i<l else tg)-s.qp[:,7:])-kd*s.qv[:,6:]; s.ctrl[:]=u.clamp(-s.tq,s.tq) if hg else u; wp.capture_launch(s.graph)
        cls.physics=physics
    patch(E.Env,False)
    if os.environ.get('TRK')=='h': import hg; patch(hg.HEnv,True)
