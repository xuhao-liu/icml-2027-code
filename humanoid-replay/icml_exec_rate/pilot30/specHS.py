"""test S with one fitted quadratic per window: for k=8 and tau=-1,+1 a full quadratic in the standard-normal coordinates z of the proposal is fitted to the realized cost of 1024 new draws per window (same clips, windows, directions and proposals as test S); the scales of all ten proposals are saved.
usage: specHS.py first m Tclip T out      env as specS.py, NQ"""
import os
s=open('/data/private/user8/opensource/icml_exec_rate/pilot29/specS.py').read(); a=s.index("    rec=dict(KS=KS_"); i=s.index("    def simu(x):"); j=s.index("    mst=simu(",i); simu_=s[i:j]; NQ=int(os.environ.get('NQ','1024'))
b="; FO[(k,t)]=fore2(cx,A,e0,RR[(k,t)],gm,MMx,PSx,Ns,n_=NM).cpu()"; assert s.count(b)==1
s=s[:a].replace(b,'')+simu_+"""    mst=simu(torch.stack(X,1)); rec=dict(J0=J0.cpu(),step=mst.cpu(),fit={},sd={q:(R@V)[:,:,:8].diagonal(dim1=1,dim2=2).cpu() for q,R in RR.items()}); k=8
    iu=torch.triu_indices(k,k,device=D); g_=torch.Generator(device=D).manual_seed(7500+ci)
    for q in ((8,-1.),(8,1.)):
        Z=[];Y=[]
        for _ in range(NQ//NB): z=torch.randn(W,NB,k,device=D,generator=g_); Z.append(z); Y.append(simu(z@RR[q]))
        Z=torch.cat(Z,1).double(); Y=torch.cat(Y,1).double(); ph=torch.cat((torch.ones_like(Z[:,:,:1]),Z,Z[:,:,iu[0]]*Z[:,:,iu[1]]),2); be=torch.linalg.solve(ph.transpose(1,2)@ph,ph.transpose(1,2)@Y[:,:,None])[:,:,0]; re=Y-(ph@be[:,:,None])[:,:,0]
        H=torch.zeros(W,k,k,device=D,dtype=torch.double); H[:,iu[0],iu[1]]=be[:,1+k:]; H=(H+H.transpose(1,2))/2; rec['fit'][q]=dict(c=be[:,0].cpu(),b=be[:,1:1+k].cpu(),H=H.cpu(),r2=(1-re.var(1)/Y.var(1)).cpu(),F1=Y.mean(1).cpu())
    torch.save(rec,f'{out}_{ci:02d}.pt'); print(ci,f's {time.time()-t0:.0f}','r2',{q:round(float(v['r2'].median()),3) for q,v in rec['fit'].items()},'J0 same as in test S up to',float((rec['J0']/torch.load(os.environ['REF']+f'_{ci:02d}.pt',weights_only=False)['J0']-1).abs().max()),flush=True)
print('JOB_OK')
"""
exec(s)
