"""usage: train.py out steps [fraction of the data]"""
from net import *
D='cuda:0'; out,steps=sys.argv[1],int(sys.argv[2]); fr=float(sys.argv[3]) if len(sys.argv)>3 else 1.; F=sorted(glob.glob('data/[0-9]*[0-9].npz')); Q,U,I=load(F); c=np.array([(int(a)*2654435761)%2**32/2**32 for a in I[:,0]]); va=c<.05; tr=~va
if fr<1: tr&=(c<.05+.95*fr)
torch.manual_seed(0); X=tokens(Q,41); Y=encode(U,Q); X,Y=X.to(D),Y.to(D); tr,va=[torch.tensor(np.flatnonzero(a),device=D) for a in (tr,va)]; net=Net().to(D); f=X[tr].flatten(0,1); net.mu[:]=f.mean(0); net.sg[:]=f.std(0).clamp(min=.05); print('segments',len(tr),len(va),'parameters',sum(p.numel() for p in net.parameters()),'target second moment by block',[round(float(Y[tr][...,a:b].square().mean()),3) for a,b in ((0,2),(2,3),(3,6),(6,35))],flush=True)
opt=torch.optim.AdamW(net.parameters(),3e-4,weight_decay=.02,betas=(.9,.98)); sch=torch.optim.lr_scheduler.LambdaLR(opt,lambda i:min(1,(i+1)/500)*(.5+.5*math.cos(math.pi*min(1,i/steps)))); t0=time.time(); best=9e9
m0=Y[tr].mean((0,1)); s0=Y[tr].std((0,1)).log(); base=nll(m0,s0,Y[va]).sum(-1).mean()
for i in range(steps+1):
    if i%500==0:
        net.eval()
        with torch.no_grad(): o=[net(X[va[j:j+64]]) for j in range(0,len(va),64)]; mu,ls=[torch.cat(a) for a in zip(*o)]; L=nll(mu,ls,Y[va]).sum(-1).mean(); r=1-((Y[va]-mu)**2).mean((0,1))/((Y[va]-m0)**2).mean((0,1)); print(f'step {i} train {float(l) if i else 0:.2f} | held-out bits per knot {float(L):.2f}, context-free {float(base):.2f}, saved {float(base-L):.2f} | explained variance xy {float(r[:2].mean()):.3f} z {float(r[2]):.3f} rot {float(r[3:6].mean()):.3f} joints {float(r[6:].mean()):.3f} | s {time.time()-t0:.0f}',flush=True)
        if L<best: best=L; torch.save(dict(net=net.state_dict(),bits=float(L),base=float(base)),out)
        net.train()
    j=tr[torch.randint(len(tr),(64,),device=D)]; x=X[j]; x=x+.02*net.sg*torch.randn_like(x); mu,ls=net(x); l=nll(mu,ls,Y[j]).sum(-1).mean(); opt.zero_grad(); l.backward(); torch.nn.utils.clip_grad_norm_(net.parameters(),1.); opt.step(); sch.step()
print('JOB_OK')
