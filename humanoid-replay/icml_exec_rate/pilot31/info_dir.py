"""info_syn.py with a score learner that reads the gradient of the scores directly, without the response.
new arm d<q>:nd=..,sg=..  : q/2 pairs of opposite random edits along the nd leading response directions of the two knots of every window. (score(+x)-score(-x))/4 = (J x)'y, whatever J is. For every window this number is
 regressed linearly on the edit coordinates of the windows j-bk..j+1 (ridge, its strength chosen per motion by leave-one-out error over pairs); the slopes, summed over the windows that an edit coordinate reaches, are the
 gradient of the cost in the edit coordinates. No error vector is reconstructed. The response enters only afterwards, as curvature: the step is the damped minimizer in the span of the probed directions.
new arm D<nd>: the same step with the gradient from the signed errors (what the span of the probed directions allows)"""
import sys; H='/data/private/user8/opensource/icml_exec_rate/pilot31/'; t=open(H+'info_syn.py').read().rsplit("\nif __name__=='__main__':",1)[0]; exec(compile(t,H+'info_syn.py','exec'),globals()); t=globals()['t']
def rep(a,b,n=1):
    global t
    assert t.count(a)==n,(a,t.count(a)); t=t.replace(a,b)
rep("in 'sSbwa' else 0","in 'sSbwad' else 0")
rep("if p['nm'][0]=='a': h2_","if p['nm'][0] in 'ad': h2_")
rep("def asm(L,v):","""KB={}; ZP={}
def basis(E,c,hh,I,ix,nd):
    B=E.response({k:v[I] for k,v in c.items()},ix)[:,:,105:175]; V=torch.linalg.eigh(B@B.transpose(2,3))[1].flip(3)[...,:nd].reshape(len(ix),E.W,2,35,nd).clone(); V[:,:,:,:2]=torch.einsum('cwab,cwkan->cwkbn',E.L.heads(hh[I]),V[:,:,:,:2].clone()); return V
def direct(E,L,H,g1,Bz,om,s0,lam,sc=None,fb=None,Z=None,bk=2):
    k,W,nd=len(H),E.W,Bz.shape[-1]; kn=2*torch.arange(W,device=D)[:,None]+torch.tensor([1,2],device=D); BB=torch.zeros(k,E.G,35,W,nd,device=D); w=torch.arange(W,device=D)
    for a in range(2): BB[:,kn[:,a],:,w]=Bz[:,:,a].transpose(0,1) if False else Bz[:,:,a].permute(1,0,2,3)
    BB=BB.reshape(k,L.n,W*nd); info=''
    if sc is None: gz=(BB.transpose(1,2)@g1[...,None])[...,0]
    else:
        h=sc.shape[2]//2; dd=(sc[:,:,:h]-sc[:,:,h:]).sum(3)/4/s0[...,None]; ok=(1-torch.maximum(fb[:,:,:h],fb[:,:,h:])).clamp(min=0); Zp=torch.cat((torch.zeros(k,h,bk,nd,device=D),Z,torch.zeros(k,h,1,nd,device=D)),2); nl=bk+2; Zl=torch.stack([Zp[:,:,j:j+nl].flatten(2) for j in range(W)],1)*ok[...,None]; dd=dd*ok
        K=Zl.transpose(2,3)@Zl; b=(Zl.transpose(2,3)@dd[...,None]); I_=torch.eye(nl*nd,device=D); best=None
        for r in (.3,1.,3.,10.,30.,100.,300.,1e3,1e4):
            A=torch.linalg.inv(K+r*(Z.square().mean()+1e-9)*I_); hat=(torch.einsum('kwpa,kwab,kwpb->kwp',Zl,A,Zl)).clamp(max=.99); e=(dd-(Zl@(A@b))[...,0])/(1-hat); er=(e.abs()*ok*(om[...,None]>0)).sum((1,2)); a=(A@b)[...,0]
            if best is None: best=(er,a,torch.full((k,),r,device=D))
            else: t_=er<best[0]; best=(torch.where(t_,er,best[0]),torch.where(t_[:,None,None],a,best[1]),torch.where(t_,torch.full((k,),r,device=D),best[2]))
        a=(best[1]*(om*s0)[...,None]).view(k,W,nl,nd); gz=torch.zeros(k,W+nl-1,nd,device=D)
        for u in range(nl): gz[:,u:u+W]+=a[:,:,u]
        gz=gz[:,bk:bk+W].flatten(1); tr=(BB.transpose(1,2)@g1[...,None])[...,0]; info=f'ridge {[round(float(v),1) for v in best[2]]} corr of the slopes with the predicted gradient {float(torch.corrcoef(torch.stack((gz.flatten(),tr.flatten())))[0,1]):.2f}'
    X=[]
    for l in LAMS: M=BB.transpose(1,2)@((H+torch.diag(lam(l)))@BB); M=M+1e-6*M.diagonal(dim1=1,dim2=2).mean(1)[:,None,None]*torch.eye(M.shape[-1],device=D); X.append((BB@-torch.linalg.solve(M,gz)[...,None])[...,0])
    Hd=H+torch.diag(lam(LAMS[1])); xs=-torch.linalg.solve(Hd,g1); dx=X[1]-xs; miss=(dx*(Hd@dx[...,None])[...,0]).sum(1)/(-(g1*xs).sum(1)); return torch.stack(X,1).view(k,3,E.G,35),miss,info
def asm(L,v):""")
rep("x_[...,:2]=torch.einsum('cwab,cnwka->cnwkb',E.L.heads(hh[I]),x_[...,:2].clone())","x_[...,:2]=torch.einsum('cwab,cnwka->cnwkb',E.L.heads(hh[I]),x_[...,:2].clone()); KB[(i,x)]=basis(E,c,hh,I,ix,nd)")
# option st: in every probing replay only every st-th window is edited (random phase), so that fewer edits mix in one score. several rounds are allowed (ROUNDS): the response stays that of the unedited command
rep("z_(W*nd).view(len(ix),nq[i],W,nd)*p['sg'])","z_(W*nd).view(len(ix),nq[i],W,nd)*p['sg']*((torch.arange(W,device=D)[None,None]+torch.randint(int(p.get('st',1)),(len(ix),nq[i],1),device=D,generator=gen))%int(p.get('st',1))==0)[...,None])")
if __import__('os').environ.get('ROUNDS'): rep("assert rounds==1","assert rounds<=8")
rep("                if nm=='vec': yh=yy","""                if nm[0] in 'dD':
                    g1_=asm(L,(J@(om[I][...,None]*yy)[...,None])[...,0]); s0=nr[...,0]**2
                    if nm[0]=='D': X,ms,inf_=direct(E,L,H,g1_,basis(E,c,hh,I,ix,int(nm[1:])),om[I],s0,lamv)
                    else:
                        P=PROBE[i,ix,:q]; Bz=KB[(i,x)]; kn=2*torch.arange(W,device=D)[:,None]+torch.tensor([1,2],device=D); Zc=torch.einsum('cwkan,cpwka->cpwn',Bz,P[:,:q//2][:,:,kn]); fb=torch.stack([SP[(i,j)][2][ix] for j in range(q)],2) if not p.get('syn',0) else torch.zeros(k,W,q,device=D)
                        if p.get('syn',0): de,do=L.predict(P); sc=torch.stack([(yy+E.Y(de[:,j],do[:,j],L.PO)).square().view(k,W,2,420).sum(3) for j in range(q)],2)
                        else: sc=torch.stack([SP[(i,j)][0][ix] for j in range(q)],2)
                        X,ms,inf_=direct(E,L,H,g1_,Bz,om[I],s0,lamv,sc,fb,Zc,int(p.get('bk',2))); print('  ',nm,p.get('sg'),p.get('syn',0),inf_,flush=True) if x==0 else 0
                    DG[i,ix]=ms; sh=X.square().mean(3,keepdim=True).sqrt(); Xs[i,ix]=X*(.5/sh.clamp(min=.5)); continue
                if nm=='vec': yh=yy""")
if __name__=='__main__': exec(compile(t,H+'info_fix.py','exec'),globals())