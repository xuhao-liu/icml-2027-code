import sys,torch,wf,numpy as np
R,_=wf.load(sys.argv[1:]); G=R['Ga'][35:,35:]; G=(G+G.T)/2; l,V=torch.linalg.eigh(G); l,V=l.flip(0),V.flip(1); nm=['x','y','z','rx','ry','rz']+[f'j{i}' for i in range(29)]
for i in range(8):
    v=V[:,i].view(4,35); e=(v**2).sum(0); t=e.topk(5); print(f'{l[i]*1e8:.0f}',' '.join(f'{nm[k]}:{float(e[k]):.2f}' for k in t.indices.tolist()),'| by knot',' '.join(f'{float(a):.2f}' for a in (v**2).sum(1)))
d=G.diagonal().view(4,35).sum(0); print('variance share by dimension',' '.join(f'{nm[k]}:{float(d[k]/d.sum()):.3f}' for k in d.topk(14).indices.tolist()))
