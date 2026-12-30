"""info_anti.py with synthetic scores, to separate the reasons why scores say little. option syn=1: the scores of the probes come from the learned response itself, |y+Jx|^2, without noise;
syn=2: the same plus the noise of real replays, |y+Jx+n|^2 with n = the scaled difference of two real replays of the unedited command. Everything else (estimator, prior, solve, step choice in the simulator) is unchanged"""
import sys; H='/data/private/user8/opensource/icml_exec_rate/pilot31/'; t=open(H+'info_anti.py').read().split("if __name__=='__main__':")[0]; exec(compile(t,H+'info_anti.py','exec'),globals()); t=globals()['t']
def rep(a,b,n=1):
    global t
    assert t.count(a)==n,(a,t.count(a)); t=t.replace(a,b)
rep("act=[(i,j) for i in range(na) for j in range(nq[i])]","act=[(i,j) for i in range(na) for j in range(nq[i]) if not par[i].get('syn',0)]")
rep("om=1/y.norm(dim=2).clamp(min=.02)*(1-bw)","""om=1/y.norm(dim=2).clamp(min=.02)*(1-bw)
        if any(p.get('syn',0)==2 for p in par):
            NR=8; Rn=E.sims(cl.repeat(NR),torch.zeros(NR*m,G,35,device=D),4711); hn=E.h[cl.repeat(NR)]; en,on,cn=E.obs(Rn,torch.arange(NR*m,device=D),hn,None); YN=E.Y(en,on,E.PO_(hn)).view(NR,m,W,840); bn=cn['bw'][:,0].view(NR,m,W); print('   replay noise: |y1-y2|^2/2 over |y|^2, median',round(float(((YN[0]-YN[1]).square().sum(2)/2/YN[0].square().sum(2).clamp(min=1e-9)).median()),4),flush=True)""")
rep("g0=lambda k_:","sy=p.get('syn',0); g0=lambda k_:")
rep("else g0(0)-s2[:,:,None]-h_(dy); fb=g0(2)[:,:,:q]+g0(2)[:,:,q:] if an else g0(2)","""else (None if sy else g0(0)-s2[:,:,None]-h_(dy)); fb=g0(2)[:,:,:q]+g0(2)[:,:,q:] if an else (torch.zeros(k,W,q,device=D) if sy else g0(2))
                    if sy:
                        nz=0.
                        if sy==2: a1_=torch.randint(NR,(k,W,q),device=D,generator=gen); b1_=(a1_+1+torch.randint(NR-1,(k,W,q),device=D,generator=gen))%NR; kk=ix[:,None,None].expand(k,W,q); ww=torch.arange(W,device=D)[None,:,None].expand(k,W,q); nz=(YN[a1_,kk,ww]-YN[b1_,kk,ww])/2**.5; nz=nz*(1-torch.maximum(bn[a1_,kk,ww],bn[b1_,kk,ww]))[...,None]
                        ob=h_(yy[:,:,None]+dy+nz)-s2[:,:,None]-h_(dy)""")
if __name__=='__main__': exec(compile(t,H+'info_fix.py','exec'),globals())