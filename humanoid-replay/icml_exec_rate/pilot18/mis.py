"""replay of saved commands under changed physics (PROTOCOL.md). usage: mis.py first m T out cmd.pt|none,..."""
import sys,json,time; sys.path[:0]=['/data/private/user8/opensource/icml_exec_rate/pilot10']; from p10 import *; import warp as wp,mujoco as mj
first,m,T=map(int,sys.argv[1:4]); out=sys.argv[4]; Q=fresh(first,m,T); m=len(Q); res={}; t0=time.time(); tid=mj.mj_name2id(mj.MjModel.from_xml_path(E.XML),mj.mjtObj.mjOBJ_BODY,'torso_link')
def slow(e,k):
    s=e; prev=[None]
    def physics(act):
        s.last=act; tgt=(act*s.scale+s.default)[:,s.inv]; old=tgt if prev[0] is None else prev[0]
        for b in range(5): u=old if b<k else tgt; s.ctrl[:]=s.kp*(u-s.qp[:,7:])-s.kd*s.qv[:,6:]; wp.capture_launch(s.graph)
        prev[0]=tgt
    e.physics=physics; return prev
for nm in ('same','friction 0.7','friction 1.3','torso +2 kg','gains 0.9','gains 1.1','delay 8 ms'):
    o=TTC(m*8); e=o.e; w=e.wm; prev=None
    if nm[:3]=='fri': f=wp.to_torch(w.geom_friction); f*=float(nm.split()[1])
    if nm[:3]=='tor': b=wp.to_torch(w.body_mass); a=float(b.flatten()[tid]); b[...,tid]+=2.; print('torso mass',a,'->',float(b.flatten()[tid]))
    if nm[:3]=='gai': g=float(nm.split()[1]); e.kp=e.kp*g; e.kd=e.kd*g
    if nm[:3]=='del': prev=slow(e,2)
    for c in sys.argv[5].split(','):
        U=torch.zeros(m,T//KN+6,35,device=D) if c=='none' else torch.load(c).to(D)[:m]
        if prev: prev[0]=None
        g,l,f=score(o,Q,U); t='none' if c=='none' else c.split('/')[-1][:-3]; res[f'{nm}|{t}']=dict(glob=g.cpu().tolist(),loc=l.cpu().tolist(),fall=f.cpu().tolist()); json.dump(res,open(out+'.json','w')); print(f'{nm:14s} {t:26s} {float(g.mean()):7.2f} cm local {float(l.mean()):.2f} falls {100*float(f.mean()):.1f}%  s {time.time()-t0:.0f}',flush=True)
    del o,e,w; torch.cuda.empty_cache()
print('JOB_OK')
