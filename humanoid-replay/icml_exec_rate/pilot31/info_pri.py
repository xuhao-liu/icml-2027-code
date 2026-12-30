"""info_anti.py with a learned prior: option pri=1 replaces the constant prior mean by the signed error that a net predicts from the command alone (tr_e.py, env PRED), and the prior covariance by that of its residuals on other motions. arm zero:pri=1 = the correction computed from the prediction, no replay is read"""
import sys; H='/data/private/user8/opensource/icml_exec_rate/pilot31/'; t=open(H+'info_anti.py').read().split("if __name__=='__main__':")[0]; exec(compile(t,H+'info_anti.py','exec'),globals()); t=globals()['t']
def rep(a,b,n=1):
    global t
    assert t.count(a)==n,(a,t.count(a)); t=t.replace(a,b)
rep("def asm(L,v):","""from tr_e import loade
PN=loade(os.environ['PRED'])
@torch.no_grad()
def guess(E,Q,U,hh,PO):
    k,W=len(Q),E.W; x=torch.cat([ctx(E.fk,Q[i],U[i],torch.arange(len(i),device=D).repeat_interleave(W),(torch.arange(W,device=D)*20).repeat(len(i)),torch.zeros(len(i)*W,36,device=D)+torch.tensor([0,0,.8,1.]+[0.]*32,device=D),torch.zeros(len(i)*W,35,device=D))[:,:924].view(len(i),W,924) for i in torch.arange(k,device=D).split(64)]); e,o=PN(x.half().float()); o=torch.einsum('cwba,cwb->cwa',E.L.heads(hh),o); return E.Y(e,o,PO)
def prior2(E,Q):
    a=E.Q,E.m,E.h; E.Q=Q; E.m=len(Q); E.h=head(Q[:,20*torch.arange(E.W,device=D)]); cl=torch.arange(E.m,device=D); Z0=torch.zeros(E.m,E.G,35,device=D); R=E.sims(cl,Z0,991); e,o,c=E.obs(R,cl,E.h,None); PO=E.PO_(E.h); y=E.Y(e,o,PO); g=guess(E,Q,Z0,E.h,PO); ok=(c['bw'][:,0]==0); print('prediction from the command: explained share of the errors on other motions',round(float(1-(y-g)[ok].square().sum()/y[ok].square().sum()),3),flush=True); z=((y-g)/y.norm(dim=2,keepdim=True).clamp(min=1e-6))[ok]; m=z.mean(0); C=(z-m).T@(z-m)/len(z); E.Q,E.m,E.h=a; E.OO.clear(); return m,C+1e-5*C.diagonal().mean()*torch.eye(840,device=D)
def asm(L,v):""")
rep("m0,C0=prior(E,Qp)","m0,C0=prior(E,Qp); m1,C1=prior2(E,Qp)")
rep("om=1/y.norm(dim=2).clamp(min=.02)*(1-bw)","om=1/y.norm(dim=2).clamp(min=.02)*(1-bw); yp=guess(E,Q,torch.zeros(m,G,35,device=D),E.h,PO[:m]).repeat(na,1,1); ok_=(bw[:m]==0); print('explained share here',round(float(1-(y-yp)[:m][ok_].square().sum()/y[:m][ok_].square().sum()),3),flush=True)")
rep("mb=nr*m0; Cb=C0","pr_=p.get('pri',0)>0; mb=yp[I]+(0 if nm=='zero' else 1)*nr*m1 if pr_ else nr*m0; Cb=C1 if pr_ else C0")
if __name__=='__main__': exec(compile(t,H+'info_fix.py','exec'),globals())
