"""the sequential correction pass entirely on the CPU. The loop (`run`, `window`, `bake`, `score`) is the same source text as the card version with the device changed; only the physics engine differs (MuJoCo C, 1 ms steps, same model file, same PD law)
usage: cbake.py time | cbake.py cmp first m T file.pt"""
import os,sys,ctypes,types; P_='/data/private/user8/opensource/icml_exec_rate/'; sys.path[:0]=[P_+'pilot10',P_+'pilot8',P_+'pilot7']; CPU_ONLY=len(sys.argv)<2 or sys.argv[1]=='time'
import p10 as G; from p10 import np,torch,time,E,TTC,fresh
def twin(name,path,sub):
    s=open(path).read()
    for a,b in sub: assert a in s,(name,a); s=s.replace(a,b)
    m=types.ModuleType(name); m.__file__=path; sys.modules[name]=m; exec(compile(s,path,'exec'),m.__dict__); return m
twin('ttc4c',P_+'pilot7/ttc4.py',[("D='cuda:0'","D='cpu'")]); C=twin('p10c',P_+'pilot10/p10.py',[('from ttc4 import *','from ttc4c import *')])
V2=twin('v2netc',E.O+'v2net.py',[("y=torch.bmm(Z[b:b+256],s.half[un[b:b+256]]); Z[b:b+256]=torch.bmm(silu(y[...,:256])*y[...,256:],s.down[un[b:b+256]])","for j_ in range(b,min(b+256,len(un))): i_=int(un[j_]); y=Z[j_]@s.half[i_]; Z[j_]=(silu(y[...,:256])*y[...,256:])@s.down[i_]")]).V2 # same arithmetic, no copies of the expert weights
LIB=ctypes.CDLL(P_+'pilot14/phys.so'); LIB.init.argtypes=[ctypes.c_char_p,ctypes.c_double,ctypes.c_int]; dp=np.ctypeslib.ndpointer(np.float64,flags='C'); LIB.step.argtypes=[ctypes.c_int]+[dp]*6+[ctypes.c_int]*2
class Env(E.Env):
    def __init__(s,n):
        dev='cpu'; s.n,s.dev=n,dev; z=np.load(E.O+'env.npz'); t=lambda a,d=torch.float32:torch.tensor(np.array(a),dtype=d); s.fk=E.FK(z,dev); s.perm,s.inv=t(z['perm'],torch.long),t(z['inv'],torch.long); s.scale,s.default,s.kp,s.kd=[t(z[k]) for k in ('scale','default','kp','kd')]; s.net=V2(dev); s.g=torch.Generator().manual_seed(0); s.sixty=torch.arange(1,6); s.train=False
        s.qp,s.qv,s.wsa,s.ctrl=[torch.zeros(n,k) for k in (36,35,35,29)]; s.m=torch.zeros(n,dtype=torch.long); s.t=torch.zeros_like(s.m); s.age=torch.zeros_like(s.m); s.w=torch.zeros(n,2); s.last=torch.zeros(n,29); s.prev=torch.zeros(n,2,29); s.fresh0=torch.ones(n,dtype=torch.bool); s.C=s.net.fresh(n); s.CT=s.net.fresh(n); s.p,s.d=[x.double().numpy() for x in (s.kp,s.kd)]; assert LIB.init(E.XML.encode(),.001,n)==36
    def physics(s,act):
        s.last=act; q,v,w,t=[x.double().numpy().copy() for x in (s.qp,s.qv,s.wsa,(act*s.scale+s.default)[:,s.inv])]; LIB.step(s.n,q,v,w,t,s.p,s.d,5,4); s.qp[:]=torch.from_numpy(q); s.qv[:]=torch.from_numpy(v); s.wsa[:]=torch.from_numpy(w)
class CTTC(C.TTC):
    def __init__(s,n): s.n=n; s.e=Env(n); s.fk=s.e.fk; s.g=torch.Generator().manual_seed(0); s.steps=0
if __name__=='__main__':
    if sys.argv[1]=='time':
        Q=fresh(0,1,1000).cpu(); U=torch.zeros(1,106,35)
        for th in (4,8):
            torch.set_num_threads(th); o=CTTC(8); C.bake(o,Q[:,:100],U[:,:16],.5); t=time.time(); C.bake(o,Q[:,:400],U[:,:46],.5); print(f'torch threads {th}: bake {(time.time()-t)*1e3/400:.2f} ms per control step'); e=o.e
            for k,f in dict(sense=e.sense,base=e.base,net=lambda:e.net(e.base(),e.C),physics=lambda:e.physics(e.last)).items():
                e.sense(); t=time.time()
                with torch.no_grad():
                    for _ in range(100): f()
                print(f'   {k} {(time.time()-t)*10:.2f} ms',flush=True)
    else:
        first,m,T=map(int,sys.argv[2:5]); Q=fresh(first,m,T); U=torch.load(sys.argv[5],map_location='cpu')[:m]; o=TTC(m*8); torch.set_num_threads(8); c=CTTC(m*8); r={}
        for nm in ('raw','card bake','cpu bake'):
            t=time.time(); V=U if nm=='raw' else G.bake(o,Q,U.cuda(),.5).cpu() if nm=='card bake' else C.bake(c,Q.cpu(),U,.5); t=time.time()-t; V=torch.nn.functional.pad(V,(0,0,0,max(0,T//10+6-V.shape[1])))
            for sn in ('card','cpu'): g,l,f=G.score(o,Q,V.cuda()) if sn=='card' else C.score(c,Q.cpu(),V); print(f'{nm:10s} ({t:.0f} s) replayed on {sn:4s}: {float(g.mean()):.2f} cm, local {float(l.mean()):.2f}, falls {100*float(f.mean()):.1f}%',flush=True)
    print('JOB_OK')