"""info_anti.py with a score learner that doubts the response. option tau>0: the true effect of the local features (knots, shifts, start offset) on the errors of a window is J+E with E unknown; its contribution E y to the
gradient of the score has a Gaussian prior with standard deviation tau times that of the predicted gradient J y, coordinate by coordinate, and it is the same for all probes. The regression infers y and E y together, and the
solve uses the gradient J y + E y. tau -> 0 gives back the learner of info_anti.py; a large tau estimates the gradient from the scores alone, without the response"""
import sys; H='/data/private/user8/opensource/icml_exec_rate/pilot31/'; t=open(H+'info_anti.py').read().split("if __name__=='__main__':")[0]; exec(compile(t,H+'info_anti.py','exec'),globals()); t=globals()['t']
def rep(a,b,n=1):
    global t
    assert t.count(a)==n,(a,t.count(a)); t=t.replace(a,b)
rep("mb=nr*m0; Cb=C0","mb=nr*m0; Cb=C0; ZT=None")
rep("S_=CF@F.transpose(2,3)+torch.diag_embed(nv+1e-6*s0[...,None]**2); yh=mb+(CF.transpose(2,3)@torch.linalg.solve(S_,(ob_-(F@mb[...,None])[...,0])[...,None]))[...,0]","""S_=CF@F.transpose(2,3)+torch.diag_embed(nv+1e-6*s0[...,None]**2); tau=p.get('tau',0.)
                        if tau>0:
                            xf=P.flatten(2); Ph=torch.cat((xf,torch.einsum('czn,cln->clz',L.Z,xf),torch.zeros(k,q,1,device=D)),2)[:,:,L.ix].transpose(1,2); chk=float((Ph@J-dy).norm()/dy.norm()); assert chk<1e-3,chk
                            Da=[tau**2*s0[...,None]*((Ja@Cc)*Ja).sum(3) for Ja,Cc in ((J[...,:420],Cb[:420,:420]),(J[...,420:],Cb[420:,420:]))]; S_[:,:,:q,:q]+=4*(Ph*Da[0][:,:,None])@Ph.transpose(2,3); S_[:,:,q:,q:]+=4*(Ph*Da[1][:,:,None])@Ph.transpose(2,3)
                        al=torch.linalg.solve(S_,(ob_-(F@mb[...,None])[...,0])[...,None]); yh=mb+(CF.transpose(2,3)@al)[...,0]
                        if tau>0: ZT=2*Da[0]*(Ph.transpose(2,3)@al[:,:,:q])[...,0]+2*Da[1]*(Ph.transpose(2,3)@al[:,:,q:])[...,0]""")
rep("gv=asm(L,(J@(om[I][...,None]*yh)[...,None])[...,0])","gv=asm(L,(J@(om[I][...,None]*yh)[...,None])[...,0]+(0. if ZT is None else om[I][...,None]*ZT))")
if __name__=='__main__': exec(compile(t,H+'info_fix.py','exec'),globals())