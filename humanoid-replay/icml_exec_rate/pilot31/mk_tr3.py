"""tr2.py -> tr3.py. RMAX: only windows of rounds <= RMAX (0 = replays of unedited or randomly edited commands, no earlier response involved); MASK=e: the net does not see the error trajectory, MASK=ref: it sees the command only (first 924 columns), by an infinite scale of the hidden columns, so nothing changes at test time"""
t=open('tr2.py').read()
def rep(a,b):
    global t
    assert t.count(a)==1,(a,t.count(a)); t=t.replace(a,b)
rep("te=torch.isin(fid,held); va=","rm=int(os.environ.get('RMAX','9')); keep_=rd<=rm; te=torch.isin(fid,held); va=")
rep("tr=torch.nonzero(~te&~va&use)[:,0]","tr=torch.nonzero(~te&~va&use&keep_)[:,0]; print('rounds',torch.bincount(rd.long()).tolist(),'kept',int(keep_.sum()),flush=True)")
rep("M.sd[:]=c[i_].std(0).clamp(min=1e-3).to(D)","M.sd[:]=c[i_].std(0).clamp(min=1e-3).to(D); mk_=os.environ.get('MASK',''); C0_=cx.shape[1]; assert C0_==1036; M.sd[(C0_ if mk_=='e' else 924 if mk_=='ref' else c.shape[1]):]=1e9")
open('tr3.py','w').write(t); print('ok')
