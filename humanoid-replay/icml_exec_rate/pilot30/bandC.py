import sys,glob,json,torch,numpy as np
o={}
for t,P,H in(('HoloMotion',sys.argv[1],sys.argv[3]),('Humanoid-GPT',sys.argv[2],sys.argv[4])):
    A=[torch.load(f,weights_only=False) for f in sorted(glob.glob(P+'_[0-9][0-9].pt'))]; ok=[a['J0']<.1 for a in A]; w=np.concatenate([[i]*int(k.sum()) for i,k in enumerate(ok)]); W=[np.flatnonzero(w==i) for i in range(len(A))]; r=np.random.default_rng(0); IX=[np.concatenate([W[i] for i in r.integers(0,len(A),len(A))]) for _ in range(1000)]; J=torch.cat([a['J0'][k] for a,k in zip(A,ok)]); d={'step':float((torch.cat([a['step'][k] for a,k in zip(A,ok)])/J).mean())}; c=json.load(open(H+'_common.json'))
    for q in('with','none','against'): m=(torch.cat([a['meas'][q][k] for a,k in zip(A,ok)])/J[:,None]).numpy(); b=np.stack([m[i].mean(0) for i in IX]); d['m_'+q]=dict(m=m.mean(0).round(4).tolist(),lo=np.quantile(b,.05,axis=0).round(4).tolist(),hi=np.quantile(b,.95,axis=0).round(4).tolist()); d['cb_'+q]=np.round(c['cb_'+q],4).tolist(); d['ce_'+q]=np.round(c['ce_'+q],4).tolist()
    o[t]=d
print(json.dumps(o))
