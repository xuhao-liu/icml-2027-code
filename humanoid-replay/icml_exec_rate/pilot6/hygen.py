"""HY-Motion samples for PROTOCOL.md: full path, one-step endpoint estimates along it, and few-step runs, all from the same noise"""
import sys,json,time,numpy as np,torch
sys.path.insert(0,'/data/private/user8/opensource/icml_exec_rate/pilot6')
torch.cuda.set_per_process_memory_fraction(.62)
from hy_common import load_pipeline
D='cuda:0'; C='/data/private/user8/opensource/borderline/data/runs/confirm/confirm_v11_20261029/'; NS=4; LEN=150; BS=int(sys.argv[1]) if len(sys.argv)>1 else 24
P=[json.loads(l) for l in open(C+'prompts.jsonl')]; pipe=load_pipeline(torch.device(D),text_encoder=False); pipe.eval(); H=torch.load('/data/private/user8/opensource/icml_exec_rate/pilot6/text.pt')
from hymotion.pipeline.motion_diffusion import length_to_mask
net=pipe.motion_transformer; g=5.0
def field(idx,L):
    v=H['text_vec_raw'][idx].to(D); c=H['text_ctxt_raw'][idx].to(D); cl=H['text_ctxt_raw_length'][idx].to(D); b=len(idx); cm=length_to_mask(cl,c.shape[1]); xm=length_to_mask(torch.full((b,),LEN,device=D),L)
    v,c,cm=pipe._maybe_inject_source_token(v,c,cm,None,trigger_sources={'Taobao','Game'}); cm=length_to_mask(cl,c.shape[1])
    v2=torch.cat((pipe.null_vtxt_feat.expand(*v.shape),v)); c2=torch.cat((pipe.null_ctxt_input.expand(*c.shape) if pipe.enable_ctxt_null_feat else c,c)); cm2=torch.cat((cm,cm)); xm2=torch.cat((xm,xm))
    def f(t,x,amp=True):
        with torch.autocast('cuda',dtype=torch.bfloat16,enabled=amp): o=net(x=torch.cat((x,x)),ctxt_input=c2,vtxt_input=v2,timesteps=torch.full((2*b,),t,device=D),x_mask_temporal=xm2,ctxt_mask_temporal=cm2)
        a,z=o.float().chunk(2); return a+g*(z-a)
    return f
def noise(seeds): return pipe.noise_from_seeds(torch.zeros(1,pipe.train_frames,201,device=D),seeds,random_generator_on_gpu=pipe.random_generator_on_gpu)
def dec(x):
    o=pipe.decode_motion_from_latent(x,should_apply_smooothing=True); return o['rot6d'].numpy().astype('f'),o['transl'].numpy().astype('f')
def euler(f,x,K,take=()):
    E={}; h=1/K
    for i in range(K):
        t=i*h; v=f(t,x)
        for e in take:
            if abs(t-e)<1e-6: E[e]=x+(1-t)*v
        x=x+h*v
    return x,E
with torch.inference_mode():
    L=360
    ex=[.1,.2,.3,.4,.5,.6,.7,.8,.9]; ks=[4,8,12]; names=['full']+[f'exit{e}' for e in ex]+[f'few{k}' for k in ks]; R={n:[] for n in names}; X={n:[] for n in names}; jobs=[(p,s) for s in range(NS) for p in range(len(P))]; t0=time.time(); sec={}
    for j in range(0,len(jobs),BS):
        J=jobs[j:j+BS]; f=field(torch.tensor([p for p,_ in J]),L); y=noise([700000+1000*s+p for p,s in J])[:,:L]; x,Ex=euler(f,y,50,ex); out={'full':x,**{f'exit{e}':Ex[e] for e in ex}}
        for k in ks: out[f'few{k}']=euler(f,y,k)[0]
        for n in names: r,tr=dec(out[n][:,:LEN]); R[n].append(r); X[n].append(tr)
        if j//BS%8==7 or j+BS>=len(jobs): np.savez('/data/private/user8/opensource/icml_exec_rate/pilot6/hy_raw.npz',jobs=np.array(jobs[:j+len(J)]),names=np.array(names),**{'R_'+n:np.concatenate(R[n]) for n in names},**{'X_'+n:np.concatenate(X[n]) for n in names})
        if j//BS%2==0: print(j+len(J),'of',len(jobs),'s',round(time.time()-t0),flush=True)
print('JOB_OK')
