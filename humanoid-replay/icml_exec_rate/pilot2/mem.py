"""exploratory: is the start state forgotten per second or per footstep? segments started from the reference pose, 12 s horizon"""
src_=open('par.py').read().split('OUT=[]')[0]; exec(src_)
R=601; sts=torch.arange(200,900,100,device=D); m=len(sts); use=torch.nonzero(seg<m)[:,0]; st=200+100*(seg%m); O,_=go(mid,st,st,R); O=O[use].view(W,m,R,36); y=torch.stack([Y(O[:,i]) for i in range(m)],1)
idx=sts[:,None]+torch.arange(R,device=D)[None]; dist=torch.zeros(W,m,R,14,device=D); flo=dist.clone(); prs=[(a,b) for a in range(0,8) for b in range(8,14)]
for i in range(m):
    for r in range(8): dist[:,i]+=((y[:,i]-YA[:,r][:,idx[i]])**2).sum(-1)/8
    for a,b in prs[::6]: flo[:,i]+=((YA[:,a][:,idx[i]]-YA[:,b][:,idx[i]])**2).sum(-1)/len(prs[::6])
# reference touchdowns: world ankle speed above .4 m/s = swing, swing->stance = touchdown
P=[]
for a in q.split(256): r=q2m(a[...,3:7].reshape(-1,4)); p,_=fk(a[...,7:].reshape(-1,29),a[...,:3].reshape(-1,3),r); P.append(p[:,[3,6]].view(-1,T,2,3))
P=torch.cat(P); v=(P[:,5:]-P[:,:-5]).norm(dim=-1)/.1; v=torch.cat((v[:,:1].expand(-1,2,-1),v,v[:,-1:].expand(-1,3,-1)),1); sw=v>.4; td=torch.zeros_like(sw); td[:,1:]=sw[:,:-1]&~sw[:,1:]; print('touchdowns per second (both feet)',round(float(td.float().sum()/W/30),2)); both=[torch.cumsum(td[:,s:s+R].float(),1) for s in sts.tolist()]; c=torch.stack(both,1); nmin=c.min(-1).values; ntot=c.sum(-1)  # [W,m,R]
g_=okw; good=torch.stack([~fell(O[:,i],q[:,int(s_):int(s_)+R]) for i,s_ in enumerate(sts)],1)[g_]; print('segments that fall after a reference start',int((~good).sum()),'of',good.numel()); X=(dist-flo)[g_][good]; Fl=flo[g_][good]; nm=nmin[g_][good]; nt=ntot[g_][good]; names={'all':list(range(14)),'feet':[3,6],'knees':[2,5],'trunk+arms':[0,7,8,9,10,11,12,13]}
print('time since start s      ',[t*.02 for t in (0,25,50,100,150,200,300,400,500,600)])
for k,ix in names.items(): x=X[...,ix].mean(-1); f=Fl[...,ix].mean(-1); print('excess energy / late floor',k,np.round([float(x[...,max(0,t-10):t+11].mean()/f[...,300:].mean()) for t in (0,25,50,100,150,200,300,400,500,600)],2))
x=X.mean(-1); f0=float(Fl[...,300:].mean()); print('excess energy / late floor by time (rows) and number of times BOTH feet have been re-planted (cols 0,1,2,3-4,5+); n in brackets')
for lo,hi in ((25,50),(50,100),(100,150),(150,200),(200,300),(300,450),(450,600)):
    row=[]
    for a,b in ((0,0),(1,1),(2,2),(3,4),(5,999)):
        w=(nm>=a)&(nm<=b); w=w.clone(); w[...,:lo]=False; w[...,hi:]=False; row.append(f'{float(x[w].mean())/f0:6.2f} [{int(w.any(-1).sum()):4d}]' if w.any() else '   -  ')
    print(f'{lo*.02:4.1f}-{hi*.02:4.1f}s',' '.join(row))
t=torch.arange(R,device=D).float()[None].expand_as(x); w=(t>25); ly=x[w].clamp(min=f0*.02).log(); 
def r2(*c): A_=torch.stack([torch.ones_like(ly)]+[a[w].float() for a in c],1); b=torch.linalg.lstsq(A_,ly[:,None]).solution; e_=ly-(A_@b)[:,0]; return float(1-e_.var()/ly.var()),[round(float(z),3) for z in b[:,0]]
print('log excess explained by: seconds',r2(t*.02),'| both-feet replants',r2(nm.clamp(max=8)),'| total touchdowns',r2(nt.clamp(max=16)),'| both',r2(t*.02,nm.clamp(max=8)))
np.savez('mem.npz',x=x.cpu().numpy(),nm=nm.cpu().numpy(),nt=nt.cpu().numpy(),f=Fl.mean(-1).cpu().numpy()); print('JOB_OK')