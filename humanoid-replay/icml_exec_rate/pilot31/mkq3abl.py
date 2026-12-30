"""ablations of Ours-20 on the motions of the third blind test, described without rules -> q3d.txt (HoloMotion), q3dh.txt (Humanoid-GPT); run after q3c/q3ch"""
from mkq3 import C,OPT,H,a
def lines(h):
    p='TRK=h ' if h else ''; x='_h' if h else ''; net='r2h_c2.pt' if h else 'r2_c2.pt'; r='r2h_' if h else 'r2_'; B=f'{C},{OPT},lam=0.003,rf=4'
    q=lambda e,log,out,nt,v:f'{p}SRC={H} RP=64 J1=1 SEED=100 {e}M0=2 b3_{log}{x}.log edit7.py {a} b3_{out}{x} {nt} "9 1 2" {v}'
    V=lambda *o:' '.join(f'{B},{s}' for s in o)
    return [q('AB=1 ','A1','Afb',r+'fb.pt',B),q('AB=1 ','A2','Anf',r+'nf.pt',B),q('AB=1 NOFB=1 ','A3','Anofb',net,B),
        q('AB=3 ','A4','Avar',net,V('upd=0,ab=upd','irl=0,ab=irl','wl=0,ab=wl')),q('AB=2 ','A5','Avar',net,V('up=1,dn=1,da=0,ab=lam','js=0,ab=js')),q('AB=2 ','A6','Avar',net,V('rf=0,ab=rf','kp=0,ab=kp')),
        q('AB=1 ','A7','D30',r+'n30k.pt',B),q('AB=1 ','A8','D100',r+'n100k.pt',B),q('AB=1 ','A9','D300',r+'n300k.pt',B)]
if __name__=='__main__':
    for h,f in ((0,'q3d.txt'),(1,'q3dh.txt')): open(f,'w').write('\n'.join(lines(h))+'\n')
