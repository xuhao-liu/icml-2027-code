import json,sys,numpy as np
def L(*f):
    R={}
    for x in f: R.update(json.load(open(x)))
    return R
def rat(R,a,b):
    ix=np.random.default_rng(0).integers(0,len(R[a]['glob']),(10000,len(R[a]['glob']))); o=[]
    for q in ('glob','loc'): x=np.log(R[a][q])-np.log(R[b][q]); g=np.exp(x[ix].mean(1)); o.append(f'{q} {np.exp(x.mean()):.3f} [{np.quantile(g,.05):.3f},{np.quantile(g,.95):.3f}]')
    print(f'{a[-44:]:44s} / {b[-40:]:40s}',' | '.join(o),f"| falls {100*np.mean(R[a]['fall']):.1f} {100*np.mean(R[b]['fall']):.1f}")
if __name__=='__main__':
    H=L('gd2h.json','gdh.json'); o='r1h_30_2_5_4_.2.pt:check0.5'
    for b in ('../pilot25/Bh_seq:4-80-40-20.pt:check0.5','../pilot25/Bh_cem:8-40.pt:check0.5','../pilot25/Bh_seq:4-80-40-20.pt','../pilot25/Bh_cem:8-40.pt'): rat(H,o,b)
    H=L('gd.json'); o='r1_30_2_5_4_.2.pt:check0.5'
    for b in ('../pilot25/B_seq:4-80-40-20.pt:check0.5','../pilot25/B_cem:8-40.pt:check0.5','../pilot25/B_seq:4-80-40-20.pt','../pilot25/B_cem:8-40.pt'): rat(H,o,b)
