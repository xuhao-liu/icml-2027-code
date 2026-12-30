"""HoloMotion v2.0 in batched torch, weights read from the released ONNX. Frozen."""
import torch,numpy as np
PATH='/home/user8/borderline_run_storage/rejoin_peer_run_c6a2386c/v2/model_10500.onnx'
def weights():
    import onnx; from onnx import numpy_helper as H
    m=onnx.load(PATH); W={i.name.replace('actor_module.',''):H.to_array(i) for i in m.graph.initializer}
    big=[(n.output[0],H.to_array(n.attribute[0].t)) for n in m.graph.node if n.op_type=='Constant']; idx=[a for _,a in big if a.shape==(655,)][0]; rope=[a for _,a in big if a.shape==(8192,64)]
    meta={p.key:p.value for p in m.metadata_props}; return W,idx,rope,meta
class V2(torch.nn.Module):
    def __init__(s,dev):
        super().__init__(); W,idx,rope,s.meta=weights(); t=lambda a:torch.tensor(np.array(a),device=dev); s.w={k:t(v) for k,v in W.items() if v.dtype==np.float32}; s.idx=t(idx).long(); s.cos,s.sin=t(rope[0]),t(rope[1]); s.dev=dev; s.freq=10000.**(torch.arange(32,device=dev)/32.); s.half=s.w['layers.0.gate_up_proj']; s.down=s.w['layers.0.down_proj']
    def fresh(s,n): return dict(k=torch.zeros(n,32,4,64,device=s.dev),v=torch.zeros(n,32,4,64,device=s.dev),t=torch.zeros(n,dtype=torch.long,device=s.dev))
    def reset(s,C,i): C['k'][i]=0; C['v'][i]=0; C['t'][i]=0
    @torch.no_grad()
    def forward(s,obs,C,feat=False):
        w=s.w; n=len(obs); silu=torch.nn.functional.silu; rms=lambda x:x/torch.sqrt((x*x).mean(-1,keepdim=True)+1e-6); lin=lambda x,k:x@w[k+'.weight'].T+w[k+'.bias']; assert int(C['t'].max())<8128
        x=((obs-w['obs_normalizer._mean'])/w['onnx::Div_565']).clamp(-10,10); h=lin(silu(lin(x,'obs_embed.0')),'obs_embed.2'); r=lin(silu(lin(x[:,s.idx],'router_obs_embed.0')),'router_obs_embed.2')
        z=rms(h)*w['layers.0.norm1.weight']; q=rms((z@w['onnx::MatMul_570']).view(n,8,64))*w['layers.0.attn.q_norm.weight']; kv=(z@w['onnx::MatMul_576']).view(n,2,4,64); k=rms(kv[:,0])*w['layers.0.attn.k_norm.weight']; t=C['t']; co,si=s.cos[t][:,None],s.sin[t][:,None]
        ro=lambda a:a*co+torch.cat((-a[...,32:],a[...,:32]),-1)*si; q,k=ro(q),ro(k); a=torch.arange(n,device=s.dev); C['k'][a,t%32]=k; C['v'][a,t%32]=kv[:,1]; valid=torch.arange(32,device=s.dev)[None]<(t+1).clamp(max=32)[:,None]
        K=C['k'].permute(0,2,1,3).repeat_interleave(2,1); V=C['v'].permute(0,2,1,3).repeat_interleave(2,1); at=torch.einsum('nhd,nhsd->nhs',q,K)/8.; at=at.masked_fill(~valid[:,None],-3.4e38).softmax(-1); o=torch.einsum('nhs,nhsd->nhd',at,V)*torch.sigmoid(z@w['onnx::MatMul_639'])[...,None]; h=h+o.reshape(n,512)@w['onnx::MatMul_644']; C['t']=t+1
        z=rms(h)*w['layers.0.norm2.weight']; u=z@w['onnx::MatMul_645']+w['layers.0.shared_experts.gate_up_proj.bias']; g=(silu(u[:,:256])*u[:,256:])@w['onnx::MatMul_646']+w['layers.0.shared_experts.down_proj.bias']
        lo=(r@w['onnx::MatMul_647']); e=lo.topk(2,-1).indices; p=lo.softmax(-1).gather(-1,e); p=p/p.sum(-1,keepdim=True).clamp(min=1e-20); m=torch.zeros_like(h); flat=e.reshape(-1); src=a.repeat_interleave(2); wt=p.reshape(-1); O=torch.empty(2*n,512,device=s.dev)
        order=flat.argsort(); fe=flat[order]; un,cnt=fe.unique_consecutive(return_counts=True); L=0; mx=int(cnt.max()); pad=torch.zeros(len(un),mx,dtype=torch.long,device=s.dev); start=cnt.cumsum(0)-cnt; pos=torch.arange(2*n,device=s.dev)-start.repeat_interleave(cnt); row=torch.arange(len(un),device=s.dev).repeat_interleave(cnt); Z=torch.zeros(len(un),mx,512,device=s.dev); Z[row,pos]=z[src[order]]
        for b in range(0,len(un),256):
            y=torch.bmm(Z[b:b+256],s.half[un[b:b+256]]); Z[b:b+256]=torch.bmm(silu(y[...,:256])*y[...,256:],s.down[un[b:b+256]])
        O[order]=Z[row,pos]; m.index_add_(0,src,O*wt[:,None]); f=rms(h+g+m)*w['norm_f.weight']; act=lin(silu(lin(f,'action_mu_head.0')),'action_mu_head.2'); return (act,f) if feat else act
if __name__=='__main__':
    import onnxruntime as ort,time
    dev='cuda'; N=V2(dev); o=ort.SessionOptions(); o.intra_op_num_threads=4; s=ort.InferenceSession(PATH,o,providers=['CPUExecutionProvider']); rng=np.random.default_rng(0); mu,sd=N.w['obs_normalizer._mean'].cpu().numpy(),N.w['onnx::Div_565'].cpu().numpy(); B=6; T=45; X=(mu+sd*rng.normal(size=(T,B,1378))*.7).astype('f'); C=N.fresh(B); P=[np.zeros((1,2,1,32,4,64),'f') for _ in range(B)]; e=0
    for t in range(T):
        a=N(torch.tensor(X[t],device=dev),C).cpu().numpy()
        for b in range(B): r,P[b]=s.run(['actions','present_key_values'],dict(obs=X[t,b:b+1],past_key_values=P[b],step_idx=np.array([t],dtype=np.int64))); e=max(e,float(np.abs(r[0]-a[b]).max()))
    print('max action difference vs ONNX over',T*B,'calls',e,'action scale',float(np.abs(a).mean()))
    for n in (1024,4096):
        C=N.fresh(n); x=torch.tensor((mu+sd*rng.normal(size=(n,1378))).astype('f'),device=dev); N(x,C); torch.cuda.synchronize(); t=time.time()
        for _ in range(20): N(x,C)
        torch.cuda.synchronize(); print(n,'calls/s',round(20*n/(time.time()-t)),'GB',round(torch.cuda.max_memory_allocated()/1e9,1))
