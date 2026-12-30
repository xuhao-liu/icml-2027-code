"""edit.py with the replays simulated by NW worker processes on the CPU (fcpu.py, WT threads each) and the response and the solves on the GPU.
usage: like edit.py. The judge stays on the GPU."""
import os,sys,time,subprocess,tempfile,numpy as np
from multiprocessing.connection import Listener
NW,WT=int(os.environ.get('NW','3')),os.environ.get('WT','4'); H='/data/private/user8/opensource/icml_exec_rate/pilot31/'; sys.path.insert(0,H)
d=tempfile.mkdtemp(dir='/dev/shm'); L_=Listener(d+'/s',authkey=b'x'); PR=[subprocess.Popen([sys.executable,H+'fcpu.py',H+'fwork.py',d+'/s'],env=dict(os.environ,CUDA_VISIBLE_DEVICES='',FT=WT,TT=WT),stdout=subprocess.DEVNULL) for _ in range(NW)]; CO=[L_.accept() for _ in range(NW)]
def patch(G):
    Ed,torch,D,sync,CNT=G['Ed'],G['torch'],G['D'],G['sync'],G['CNT']
    def sims(s,mid,U,seed,noise=1e-3,hold=None):
        t=sync()
        if getattr(s,'_Q',None) is not s.Q:
            for c in CO: c.send(('Q',s.Q.cpu().numpy()))
            for c in CO: c.recv()
            s._Q=s.Q
        n=len(mid); k=min(NW,n); sp=np.array_split(np.arange(n),k); m_,U_=mid.cpu().numpy(),U.cpu().numpy(); g,gy=s.g,s.gy
        for i,ix in enumerate(sp): CO[i].send(('S',(m_[ix],U_[ix],g,gy,seed*16+i,noise)))
        P=[CO[i].recv() for i in range(k)]; R={x:torch.from_numpy(np.concatenate([p[x] for p in P])).to(D) for x in P[0]}; R['ST']=[]; R['Fb']=(R['U']-U[:,:s.G])[...,[0,1,5]]; CNT[0]+=n*len(range(0,s.T-1,10))*10; s.t['sim']+=sync()-t; return R
    G['Editor'].sims=sims; Ed.sims=sims
src=open(H+'edit5.py').read(); a="if __name__=='__main__':"; assert src.count(a)==1; src=src.replace(a,"_PATCH(globals())\n"+a)
try: exec(compile(src,H+'edit5.py','exec'),dict(__name__='__main__',__file__=H+'edit5.py',_PATCH=patch))
finally:
    for p in PR: p.kill()
    import shutil; shutil.rmtree(d,ignore_errors=True)
