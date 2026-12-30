"""info_fix.py with a strict mask for a net that sees the command only (r2*_ref.pt): the command of the first round is the unedited one, so neither the replay, its state, its clamping nor its feedback shifts enter the response. One round only.
new arm a<q>: q/2 pairs of opposite random edits +x, -x; the difference of the two scores is 4 (J x)'y without even terms, so neither |y|^2 nor |J x|^2 is needed"""
import sys; H='/data/private/user8/opensource/icml_exec_rate/pilot31/'; t=open(H+'info_fix.py').read()
def rep(a,b,n=1):
    global t
    assert t.count(a)==n,(a,t.count(a)); t=t.replace(a,b)
rep("e,o,c=s.lin(R,sel[:,None].expand(-1,s.W),1,hh); return e[:,0],o[:,0],c","e,o,c=s.lin(R,sel[:,None].expand(-1,s.W),1,hh); c['sat']=torch.ones_like(c['sat']); c['U']=torch.zeros_like(c['U']); return e[:,0],o[:,0],c")
rep("rounds=A[4],A[5],int(A[6])","rounds=A[4],A[5],int(A[6]); assert rounds==1")
rep("in 'sSbw' else 0","in 'sSbwa' else 0")
rep("        DG=torch.full(","        for i,p in enumerate(par):\n            if p['nm'][0]=='a': h2_=nq[i]//2; PROBE[i,:,h2_:nq[i]]=-PROBE[i,:,:h2_]\n        DG=torch.full(")
rep("                    P=PROBE[i,ix,:q]; de,do=L.predict(P)","                    an=nm[0]=='a'; q0=q; q=q//2 if an else q; P=PROBE[i,ix,:q]; de,do=L.predict(P)")
rep("ob=torch.stack([SP[(i,j)][0][ix] for j in range(q)],2)-s2[:,:,None]-h_(dy); fb=torch.stack([SP[(i,j)][2][ix] for j in range(q)],2)","g0=lambda k_:torch.stack([SP[(i,j)][k_][ix] for j in range(q0)],2); ob=(g0(0)[:,:,:q]-g0(0)[:,:,q:])/2 if an else g0(0)-s2[:,:,None]-h_(dy); fb=g0(2)[:,:,:q]+g0(2)[:,:,q:] if an else g0(2)")
rep("if nm[0]=='s': # two scores","if nm[0] in 'sa': # two scores")
if __name__=='__main__': exec(compile(t,H+'info_fix.py','exec'),globals())
