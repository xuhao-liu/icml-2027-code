"""HY-Motion samples for PROTOCOL.md: full path, one-step endpoint estimates along it, and few-step runs, all from the same noise"""
import sys,json,time,numpy as np,torch
sys.path.insert(0,'/data/private/user8/opensource/icml_exec_rate/pilot6')
torch.cuda.set_per_process_memory_fraction(.62)
from hy_common import load_pipeline
D='cuda:0'; C='/data/private/user8/opensource/borderline/data/runs/confirm/confirm_v11_20261029/'; NS=4; LEN=150; BS=int(sys.argv[1]) if len(sys.argv)>1 else 24
P=[json.loads(l) for l in open(C+'prompts.jsonl')]; pipe=load_pipeline(torch.device(D),text_encoder=True); pipe.eval()
with torch.inference_mode():
    H=[]
    for i in range(0,len(P),8): h=pipe.encode_text({'text':[p['text'] for p in P[i:i+8]]}); H.append({k:v.cpu() for k,v in h.items()})
H={k:torch.cat([h[k] for h in H]) for k in H[0]}; print({k:tuple(v.shape) for k,v in H.items()},flush=True); pipe.text_encoder=None; import gc; gc.collect(); torch.cuda.empty_cache(); print('memory after encoder is freed GB',round(torch.cuda.memory_allocated()/1e9,2),flush=True)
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
H=torch.load('/data/private/user8/opensource/icml_exec_rate/pilot6/text.pt') if False else H; torch.save(H,'/data/private/user8/opensource/icml_exec_rate/pilot6/text.pt')
with torch.inference_mode():
    i=torch.arange(24); y=noise(list(range(90001,90025)))
    for amp in (False,True):
        f=field(i,360); f(.3,y,amp); torch.cuda.synchronize(); t0=time.time(); v=[f(t,y,amp) for t in (.3,.6)]; torch.cuda.synchronize(); print('bf16' if amp else 'fp32','s per call of 24 samples',round((time.time()-t0)/2,3),flush=True)
        if not amp: ref=v
        else: print('relative rms of the bf16 velocity',[round(float((p[:,:150]-q[:,:150]).square().mean().sqrt()/q[:,:150].std()),4) for p,q in zip(v,ref)])
    f=field(i,360); a=euler(f,y,12)[0]; g_=lambda t,x:f(t,x,False); b=euler(g_,y,12)[0]; print('12-step sample, bf16 against fp32, relative rms',round(float((a[:,:150]-b[:,:150]).square().mean().sqrt()/b[:,:150].std()),4),flush=True)
