"""test R: test T repeated on new clips with the recalibrated residual frozen. forecasts written before the edited rollouts: fore = recalibrated Monte Carlo, fore0 = the original model, closed = theorem 1(a) at the scale of the proposal (refL3_fc.py) with the recalibrated residual.
usage: specR.py first m Tclip T out     env as specT.py, CAL = residual factor"""
import os
s=open('/data/private/user8/opensource/icml_exec_rate/pilot30/specT.py').read()
def rep(s,a,b): assert s.count(a)==1,(a,s.count(a)); return s.replace(a,b)
L_=[l for l in s.split('\n') if "['def closed1('" in l]; assert len(L_)==1
s=rep(s,L_[0],"exec('@torch.no_grad()\\n'+open(P0+'pilot30/refL3_fc.py').read().replace('def fc(','def closed1('))")
s=rep(s,'\nLAM=3e-4; k=8;',"\nCAL=float(os.environ['CAL']); c_=CAL; noise0=noise\ndef noise(A,e0,cx,mm): s2,rh,Aq,cn,bet=noise0(A,e0,cx,mm); return s2*c_,rh,Aq,cn,bet\nLAM=3e-4; k=8;")
s=rep(s,"    G=lambda R:","    c_=1.; RC.clear(); FO0={}\n    for q,R in RR.items(): FO0[q]=fore2(cx,A,e0,R,gm,.3,0.,Ns,n_=NM).cpu(); RC.clear()\n    c_=CAL\n    G=lambda R:")
s=rep(s,"rec=dict(arms=list(RR),","rec=dict(arms=list(RR),fore0=FO0,cal=CAL,")
exec(s)
