"""edit7.py whose solve reads only a part of the errors (env READ): off = the horizontal offset at the window start; the errors relative to it are taken as zero, so the solve keeps the posture. use upd=0 and a response that does not see the errors (r2*_ref.pt). Scores, falls and the choice of commands are unchanged. usage as edit7.py"""
import os; t=open('/data/private/user8/opensource/icml_exec_rate/pilot31/edit7.py').read()
def rep(a,b,n=1):
    global t
    assert t.count(a)==n,(a,t.count(a)); t=t.replace(a,b)
rep("return ea,oa,c,w_.sum(1)","return ea*(0. if os.environ.get('READ')=='off' else 1.),oa,c,w_.sum(1)")
exec(compile(t,'edit8.py','exec'),globals())