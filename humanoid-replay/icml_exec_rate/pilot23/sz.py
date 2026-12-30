import torch
SC=torch.tensor([.055,.055,.0275]+[.0825]*3+[.1375]*29)
for f in ('s2_cem:8-40.pt','s2_cem:2-16.pt','s2_3-10-30-100-300_3_5_3_.2.pt','k1_R:10-30-100_2_5_3_.2_3_.1.pt'):
    try: U=torch.load(f)['U']/SC
    except Exception as e: print(f,e); continue
    d=U[:,1:]-U[:,:-1]; print(f,'rms edit in spreads: root rot %.2f legs %.2f upper %.2f'%tuple(float(U[...,a:b].square().mean().sqrt()) for a,b in ((3,6),(6,18),(18,35))),'| knot-to-knot change: root xy %.2f rot %.2f legs %.2f upper %.2f'%tuple(float(d[...,a:b].square().mean().sqrt()) for a,b in ((0,2),(3,6),(6,18),(18,35))),'| per clip legs',' '.join(f'{float(v):.2f}' for v in U[[7,10,14,3,1,12,17],:,6:18].square().mean((1,2)).sqrt()))
