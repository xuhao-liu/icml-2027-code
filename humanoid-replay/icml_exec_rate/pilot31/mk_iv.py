"""gen3.py -> gen3iv.py: also stores the random edits before the run-time feedback is added (7th entry), the instrument for the regression with feedback on"""
t=open('gen3.py').read()
def rep(a,b,n=1):
    global t
    assert t.count(a)==n,(a,t.count(a)); t=t.replace(a,b)
rep("X[...,2:]*=so[:,None,None,None]; ii=","X[...,2:]*=so[:,None,None,None]; X0=X.clone(); ii=")
a="x=X.clone(); x[...,:2]=x[...,:2]-X[:,:,2:3,:2]; x[...,:2]=torch.einsum('nab,npkb->npka',E.L.heads(hw),x[...,:2].clone()); x=x.flatten(2)*E.L.ok[wa].repeat_interleave(35,1)[:,None].float()"
def pr(v,o): return f"{o}={v}.clone(); {o}[...,:2]={o}[...,:2]-{v}[:,:,2:3,:2]; {o}[...,:2]=torch.einsum('nab,npkb->npka',E.L.heads(hw),{o}[...,:2].clone()); {o}={o}.flatten(2)*E.L.ok[wa].repeat_interleave(35,1)[:,None].float()"
assert pr('X','x')==a; rep(a,a+"; "+pr('X0','z0_'))
rep("torch.full((int(k.sum()),),r))])","torch.full((int(k.sum()),),r),z0_[k].half())])")
rep("for i in range(6)],f'{out}/{seed}","for i in range(7)],f'{out}/{seed}")
open('gen3iv.py','w').write(t)
