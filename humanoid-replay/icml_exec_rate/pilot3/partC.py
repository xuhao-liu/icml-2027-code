"""Part C: tracked execution inside motion diffusion, sequential against time-parallel projections. Saves final motions per arm."""
import sys,time,json,numpy as np,torch
sys.path.insert(0,'/data/private/user8/opensource/icml_exec_rate/gen'); from mdm import *
D='cuda:0'; OUT='/data/private/user8/opensource/icml_exec_rate/pilot3/'; T=1000
class Phys:
    """tracked execution of motions [w,T,36]; mode seq | ref | carry; S = segment length in frames"""
    def __init__(s,w,S): s.w,s.S,s.K=w,S,T//S; s.n=w*s.K; s.e=E.Env(s.n,D,motions='val.npz',lim=2); s.e.train=False; s.fk=s.e.fk; s.mem=None; s.mid=torch.arange(w,device=D).repeat_interleave(s.K); s.seg=torch.arange(s.K,device=D).repeat(w); s.sec=0.; s.depth=0
    def grab(s): e=s.e; return dict(qp=e.qp.clone(),qv=e.qv.clone(),wsa=e.wsa.clone(),last=e.last.clone(),C={k:v.clone() for k,v in e.C.items()})
    def run(s,q,mode):
        torch.cuda.synchronize(); t0=time.time(); e=s.e; e.M=Mot(q,s.fk,D); ids=torch.arange(s.n,device=D); S=s.S; H=T-1 if mode=='seq' else S
        st=torch.zeros_like(s.seg) if mode=='seq' else s.seg*S
        e.reset(ids,st.clamp(min=1),s.mid); e.t[:]=st; e.qp[:]=q[s.mid,st]; z=st==0; e.qv[z]=0.; O=torch.empty(s.n,H+1,36,device=D)
        if mode=='carry' and s.mem is not None:
            i=torch.nonzero(s.seg>0)[:,0]; m=s.mem; j=i-1; qp=m['qp'][j].clone(); qv=m['qv'][j].clone(); yaw=lambda a:rpy(q2m(a[:,3:7]))[2]
            d=yaw(q[s.mid[i],st[i]])-yaw(m['ref'][s.mid[i],st[i]]); c,sn=torch.cos(d),torch.sin(d); h=torch.stack((torch.cos(d/2),torch.zeros_like(d),torch.zeros_like(d),torch.sin(d/2)),-1); a=qp[:,3:7]; qp[:,3:7]=torch.stack((h[:,0]*a[:,0]-h[:,3]*a[:,3],h[:,0]*a[:,1]-h[:,3]*a[:,2],h[:,0]*a[:,2]+h[:,3]*a[:,1],h[:,0]*a[:,3]+h[:,3]*a[:,0]),-1); v=qv[:,:2].clone(); qv[:,0]=c*v[:,0]-sn*v[:,1]; qv[:,1]=sn*v[:,0]+c*v[:,1]
            qp[:,:2]=q[s.mid[i],st[i],:2]; e.qp[i]=qp; e.qv[i]=qv; e.wsa[i]=m['wsa'][j]; e.last[i]=m['last'][j]
            for k in e.C: e.C[k][i]=m['C'][k][j]
        O[:,0]=e.qp
        for t in range(H):
            if t%50==0: torch.cuda.empty_cache()
            e.sense(); a=e.net(e.base(),e.C); e.physics(a); e.t+=1; O[:,t+1]=torch.nan_to_num(e.qp,nan=0.,posinf=0.,neginf=0.)
        if mode!='seq': s.mem=dict(s.grab(),ref=q.clone())
        torch.cuda.synchronize(); s.sec+=time.time()-t0; s.depth+=H
        return O
    def project(s,q,mode):
        """features [w,T,35] of the executed motion and the share of samples that fell"""
        O=s.run(q,mode)
        if mode=='seq': o=O[::s.K]; return enc(o),fell(o,q)
        f=enc(O)[:,:s.S].reshape(s.w,T,35); b=torch.nn.functional.pad(q,(0,0,0,1),mode='replicate')[:,:T+1]; ix=(s.seg[:,None]*s.S+torch.arange(s.S+1,device=D)[None]).clamp(max=T-1); return f,fell(O,q[s.mid[:,None],ix]).view(s.w,s.K).any(1)
@torch.no_grad()
def sample(net,mu,sd,w,seed,arm,phys,P,steps=50):
    """DDIM; the last P denoised predictions are replaced by their tracked execution"""
    g=torch.Generator(device=D).manual_seed(seed); x=torch.randn(w,T,35,device=D,generator=g); ts=torch.linspace(1,0,steps+1,device=D); mode=dict(seq='seq',ref='ref',carry='carry',post='seq').get(arm); fr=[]; phys.mem=None; phys.sec=0.; phys.depth=0; t0=time.time(); trace=[]
    for i in range(steps):
        a,b=alpha(ts[i]),alpha(ts[i+1])
        with torch.autocast('cuda',dtype=torch.bfloat16): p=net(x,ts[i].expand(w))
        p=p.float(); e=(x-a.sqrt()*p)/(1-a).sqrt().clamp(min=1e-4)
        k=i-(steps-P) if arm!='post' else (0 if i==steps-1 else -1)
        if arm!='none' and k>=0:
            q=dec(p*sd+mu); f,z=phys.project(q,mode); fr.append(float(z.float().mean())); trace.append(f); f=torch.where(z[:,None,None],p*sd+mu,f); p=(f-mu)/sd; e=(x-a.sqrt()*p)/(1-a).sqrt().clamp(min=1e-4)
        x=b.sqrt()*p+(1-b).sqrt()*e
    torch.cuda.synchronize(); return dec(p*sd+mu),fr,time.time()-t0,trace
if __name__=='__main__':
    w,P,S,seeds=int(sys.argv[1]),int(sys.argv[2]),int(sys.argv[3]),int(sys.argv[4]); tag=sys.argv[5]; z=torch.load(ROOT+'mdm.pt',map_location=D); net=Net().to(D); net.load_state_dict(z['ema']); net.eval(); mu,sd=z['mu'].to(D),z['sd'].to(D); print('checkpoint step',z['it']); ph=Phys(w,S); sv={}
    for seed in range(seeds):
        tr={}
        for arm in ('none','post','seq','ref','carry','seq2'):
            q,fr,sec,tr[arm]=sample(net,mu,sd,w,1000+seed,arm.replace('seq2','seq'),ph,P); sv[f'{arm}_{seed}']=q.cpu().numpy().astype('f'); print(f'seed {seed} {arm}: falls per projection {np.round(fr,3)} total s {sec:.1f} physics s {ph.sec:.1f} control steps in sequence {ph.depth}',flush=True)
        def dis(a,b): return [round(100*float(((body(dec(u),ph.fk)-body(dec(v),ph.fk))**2).sum(-1).mean().sqrt()),2) for u,v in zip(tr[a],tr[b])]
        print('   body-point rms cm to the sequential run, per projection: seq rerun',dis('seq2','seq'),'ref',dis('ref','seq'),'carry',dis('carry','seq'),flush=True)
    np.savez(OUT+f'C_{tag}.npz',**sv); print('JOB_OK')