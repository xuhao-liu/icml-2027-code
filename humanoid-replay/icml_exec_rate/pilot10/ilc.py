"""iterative learning control: run the whole motion, subtract the measured error from the command, repeat. No search.
usage: ilc.py first m T out start:dims:gain:rounds ...   start = none or a saved .pt of knots; dims = xy | all"""
from p10 import *
def ilc(o,Q,U,dims,g,gj,rounds,hook,R=8,noise=1e-3):
    m,T,_=Q.shape; mid=torch.arange(m,device=D).repeat_interleave(R); G=T//KN+6; U=torch.nn.functional.pad(U.to(D),(0,0,0,max(0,G-U.shape[1])))[:,:G].clone(); z=torch.zeros(m*R,dtype=torch.long,device=D); fr=(torch.arange(1,(T-1)//KN+1,device=D)*KN)
    for it in range(rounds+1):
        hook(it,U)
        if it==rounds: break
        o.g.manual_seed(1000+it); cmd,ref=o.window(Q,mid,z,T+LA,U[mid]); _,_,X=o.run(cmd,ref,T-1,noise=noise)
        # error averaged over the copies and over 5 frames around every knot
        e=0
        for s in (-4,-2,0,2,4):
            f=(fr+s).clamp(1,T-1); x,r=X[:,f-1],ref[:,f]; dq=qmul(torch.cat((r[...,3:4],-r[...,4:7]),-1),x[...,3:7]); dq=dq*torch.sign(dq[...,:1]+1e-9); e=e+torch.cat((x[...,:3]-r[...,:3],2*dq[...,1:],x[...,7:]-r[...,7:]),-1)/5
        e=e.view(m,R,len(fr),35).mean(1); st=torch.zeros_like(e); st[...,:2]=g*e[...,:2]
        if dims=='all': st[...,2:]=gj*e[...,2:]
        k=fr//KN; U[:,k]-=st; U[:,k[-1]+1:]-=st[:,-1:]
        U[...,2:]=U[...,2:].clamp(-.5,.5)
if __name__=='__main__':
    first,m,T=map(int,sys.argv[1:4]); out=sys.argv[4]; Q=fresh(first,m,T); m=len(Q); o8=TTC(m*8); t0=time.time(); res={}
    for a in sys.argv[5:]:
        st,dims,g,gj,rounds=a.split(':'); U=torch.zeros(m,T//KN+6,35,device=D) if st=='none' else torch.load(st)
        def hook(it,U):
            gl,l,f=score(o8,Q,U); res[f'{a} r{it}']=dict(glob=gl.cpu().tolist(),loc=l.cpu().tolist(),fall=f.cpu().tolist()); json.dump(res,open(out+'.json','w')); print(f'{a} round {it}: replay {float(gl.mean()):6.2f} cm median {float(gl.median()):.2f} max {float(gl.max()):.1f} | local {float(l.mean()):.2f} | falls {100*float(f.mean()):.1f}%  s {time.time()-t0:.0f}',flush=True); torch.save(U.cpu(),f'{out}_{a.replace(":","_").replace("/","-")}_r{it}.pt')
        ilc(o8,Q,U,dims,float(g),float(gj),int(rounds),hook)
    print('JOB_OK')