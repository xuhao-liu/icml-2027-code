"""is the effect of test T due to the alignment or to a change of the true spectrum? after the fact, same clips and proposals as test T: for the arms with/against a full quadratic in the 8 standard-normal coordinates z of the proposal is fitted to the realized cost of 1024 new draws per window.
usage: specH.py first m Tclip T out      env as specT.py, NQ"""
import os
s=open('/data/private/user8/opensource/icml_exec_rate/pilot30/specT.py').read(); a=s.index("\n    for q,R in RR.items(): FO[q]="); i=s.index("    def simu(x):"); j=s.index("    mst=simu(",i); simu_=s[i:j]; NQ=int(os.environ.get('NQ','1024'))
s=s[:a]+"\n"+simu_+"""    mst=simu(x[:,None])[:,0]; rec=dict(J0=J0.cpu(),step=mst.cpu(),fit={})
    iu=torch.triu_indices(k,k,device=D)
    for q in ('with','against'):
        Z=[];Y=[]
        for _ in range(NQ//NB): z=torch.randn(W,NB,k,device=D,generator=g_); Z.append(z); Y.append(simu(z@RR[q]))
        Z=torch.cat(Z,1).double(); Y=torch.cat(Y,1).double(); ph=torch.cat((torch.ones_like(Z[:,:,:1]),Z,Z[:,:,iu[0]]*Z[:,:,iu[1]]),2); be=torch.linalg.solve(ph.transpose(1,2)@ph,ph.transpose(1,2)@Y[:,:,None])[:,:,0]; re=Y-(ph@be[:,:,None])[:,:,0]
        H=torch.zeros(W,k,k,device=D,dtype=torch.double); H[:,iu[0],iu[1]]=be[:,1+k:]; H=(H+H.transpose(1,2))/2; lin=((ph[:,:,:1+k]@be[:,:1+k,None])[:,:,0]); rec['fit'][q]=dict(c=be[:,0].cpu(),b=be[:,1:1+k].cpu(),H=H.cpu(),r2=(1-re.var(1)/Y.var(1)).cpu(),F1=Y.mean(1).cpu(),G=((RR[q]@A)@(RR[q]@A).transpose(1,2)).cpu())
    torch.save(rec,f'{out}_{ci:02d}.pt'); print(ci,f's {time.time()-t0:.0f}','r2',{q:round(float(v['r2'].median()),3) for q,v in rec['fit'].items()},flush=True)
print('JOB_OK')
"""
exec(s)
