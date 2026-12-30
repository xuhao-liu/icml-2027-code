"""gate.py : diffusion gate (rules in GATE.md). Saves costs per cell and resumes."""
import os, sys, math, types, numpy as np, torch, torch.nn.functional as F
H=os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0,H); torch.set_grad_enabled(False); torch.backends.cuda.matmul.allow_tf32=False
fs=types.ModuleType('fairscale.nn.checkpoint.checkpoint_activations'); fs.checkpoint_wrapper=lambda m,*a,**k:m
for n_ in('fairscale','fairscale.nn','fairscale.nn.checkpoint'): sys.modules[n_]=types.ModuleType(n_)
sys.modules['fairscale.nn.checkpoint.checkpoint_activations']=fs
from transformers import BertTokenizer, CLIPTokenizer, CLIPTextModel
from diffusers import UNet2DConditionModel, AutoencoderKL
import ir.models.BLIP.blip as blip
def tok():
    t=BertTokenizer.from_pretrained(H+'/w/bert'); t.add_special_tokens({'bos_token':'[DEC]'}); t.add_special_tokens({'additional_special_tokens':['[ENC]']}); t.enc_token_id=t.additional_special_tokens_ids[0]; return t
blip.init_tokenizer=tok
import ir.models.BLIP.blip_pretrain as bp; bp.init_tokenizer=tok
from ir.ImageReward import ImageReward
D='cuda'; W=H+'/w/sd/'
def load():
    global unet,vae,te,tk,rm
    kw=dict(torch_dtype=torch.float32,variant='fp16',use_safetensors=True)
    unet=UNet2DConditionModel.from_pretrained(W+'unet',**kw).to(D).eval(); vae=AutoencoderKL.from_pretrained(W+'vae',**kw).to(D).eval(); te=CLIPTextModel.from_pretrained(W+'text_encoder',**kw).to(D).eval(); tk=CLIPTokenizer.from_pretrained(W+'tokenizer')
    rm=ImageReward(H+'/w/ir/med_config.json',D); print('reward weights',rm.load_state_dict(torch.load(H+'/w/ir/ImageReward.pt',map_location='cpu',weights_only=True),strict=False)); rm=rm.to(D).float().eval()
SIG=14.6146; MU=torch.tensor([.48145466,.4578275,.40821073],device=D)[:,None,None]; SD=torch.tensor([.26862954,.26130258,.27577711],device=D)[:,None,None]
def images(z,emb):
    x=SIG*z; e=unet(x/math.sqrt(SIG**2+1),999,encoder_hidden_states=emb.expand(len(z),-1,-1)).sample
    return (vae.decode((x-SIG*e)/vae.config.scaling_factor).sample/2+.5).clamp(0,1)
def cost(z,p,bs=8):
    emb=te(tk(p,padding='max_length',max_length=77,truncation=True,return_tensors='pt').input_ids.to(D))[0]; t=rm.blip.tokenizer(p,padding='max_length',truncation=True,max_length=35,return_tensors='pt').to(D); o=[]
    for b in z.split(bs):
        im=F.interpolate(images(b.to(D),emb),224,mode='bicubic',antialias=True); o.append(-rm.score_gard(t.input_ids.expand(len(b),-1),t.attention_mask.expand(len(b),-1),(im-MU)/SD)[:,0].double().cpu())
    return torch.cat(o).numpy()
PROMPTS=['a red cube on top of a blue sphere','a photo of a brown dog wearing a green hat','an oil painting of a lighthouse in a storm at night']; SC=(.025,.05,.1,.2); n=12; q=91; m=4*q; HO=200
def cell(pi,s):
    g=torch.Generator().manual_seed(1000+pi); z0=torch.randn(4,64,64,generator=g); E=torch.randn(n,4,64,64,generator=g); G=torch.randn(m+HO,n,generator=torch.Generator().manual_seed(7000+pi*10+SC.index(s))); a=s*G
    z=(z0+torch.tensordot(a,E,1))/torch.sqrt(1+(a**2).sum(1))[:,None,None,None]; return z,G.double().numpy()
if __name__=='__main__':
    load(); os.makedirs(H+'/out',exist_ok=True)
    z,G=cell(0,.025); c=cost(z[:8],PROMPTS[0]); print('repeat noise',np.abs(c-cost(z[:8],PROMPTS[0])).max(),'batch-order noise',np.abs(c-cost(z[:8].flip(0),PROMPTS[0])[::-1]).max(),flush=True)
    for pi,p in enumerate(PROMPTS):
        for s in SC:
            f=f'{H}/out/gate_{pi}_{s}.npz'
            if os.path.exists(f): continue
            z,G=cell(pi,s); y=cost(z,p); np.savez(f+'.tmp.npz',G=G,y=y); os.rename(f+'.tmp.npz',f); print(pi,s,'cost mean %.3f sd %.3f'%(y.mean(),y.std()),flush=True)
    print('GATE_DONE')
