"""size of the probes of the info test relative to the errors: |y(x)-y(0)|/|y(0)| per window, and the same for a repeated replay without a probe. usage: delta.py first m T resp out"""
import sys; A9=sys.argv; sys.argv=['x']; from info_fix import *; sys.argv=A9
first,m,T=map(int,A9[1:4]); Q=other(os.environ['SRC'],first,m,T); Q=ema(Q) if HG else Q; E=Info(Q,A9[4]); W,G=E.W,E.G; cl=torch.arange(m,device=D); O={}
def rd(U,seed):
    R=E.sims(cl,U,seed); e,o,c=E.obs(R,cl,E.h,None); return E.Y(e,o,E.PO_(E.h)),c
with torch.no_grad():
    y0,c=rd(torch.zeros(m,G,35,device=D),100); bw=c['bw'][:,0]; gen=torch.Generator(device=D).manual_seed(5)
    cc=dict(c); B=torch.cat([E.response({k:v[i:i+1] for k,v in cc.items()},cl[i:i+1])[:,:,105:175] for i in range(m)]) # own two knots
    V_=torch.linalg.eigh(B@B.transpose(2,3))[1].flip(3); r0=[]
    for nm,nd,sg in (('repeat',0,0.),('nd3 sg.3',3,.3),('nd3 sg1',3,1.),('nd8 sg1',8,1.)):
        q=[]
        for k in range(2):
            X=torch.zeros(m,G,35,device=D)
            if nd:
                x_=torch.einsum('cwij,cwj->cwi',V_[...,:nd],torch.randn(m,W,nd,device=D,generator=gen)*sg).reshape(m,W,2,35).clone(); x_[...,:2]=torch.einsum('cwab,cwka->cwkb',E.L.heads(E.h),x_[...,:2].clone()); kn=2*torch.arange(W,device=D)[:,None]+torch.tensor([1,2],device=D); X[:,kn]=x_
            y1,c1=rd(X*SC_,200+k); ok=(bw+c1['bw'][:,0])==0; g=slice(420,840); q.append(((y1-y0)[...,g].norm(dim=2)/y0[...,g].norm(dim=2))[ok]); r0.append(0)
        q=torch.cat(q); O[nm]=[round(float(v),3) for v in torch.quantile(q,torch.tensor([.25,.5,.75]))]; print(nm,O[nm],flush=True)
print('JOB_OK')