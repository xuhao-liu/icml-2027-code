"""test T with the residual size recalibrated on the design clips of the diagnosis (one factor per tracker, the same as refS2.py mode c). after the fact: measured curves of T are reused, only the unedited trajectory is rolled out.
usage: refT.py first m Tclip T out measured_prefix design_prefix"""
import sys,glob,os
MP,DP=sys.argv[6:8]; sys.argv=sys.argv[:6]; os.environ['FC']='1'
s=open('/data/private/user8/opensource/icml_exec_rate/pilot30/specT.py').read(); L_=[l for l in s.split('\n') if "['def closed1('" in l]; assert len(L_)==1; s=s.replace(L_[0],"exec(open(P0+'pilot30/refL3_fc.py').read().replace('def fc(','def closed1(').replace('def closed1(','@torch.no_grad()\\ndef closed1(',1))"); i=s.index('LAM=3e-4; k=8;')
s=s[:i]+"""
F_=[torch.load(f,weights_only=False) for f in sorted(glob.glob(cwd+'/'+DP+'_[0-9][0-9].pt'))]; qs=list(F_[0]['st']); cat_=lambda q,n:torch.cat([a['st'][q][n][a['J0']<.1] for a in F_]); c_=float(np.exp(np.mean([np.log(float((cat_(q,'tot')-cat_(q,'lin')).mean()/cat_(q,'pres').mean())) for q in qs]))); print('calibration from',len(F_),'design clips: residual x',round(c_,3),flush=True)
c_=1.; noise0=noise
def noise(A,e0,cx,mm): s2,rh,Aq,cn,bet=noise0(A,e0,cx,mm); return s2*c_,rh,Aq,cn,bet
"""+s[i:]
exec(s)
for ci in range(m):
    a=torch.load(cwd+f'/{MP}_{ci:02d}.pt',weights_only=False); b=torch.load(f'{out}_{ci:02d}_forecast.pt',weights_only=False); print(ci,'start cost reproduced',float((a['J0']/b['J0']-1).abs().max())); a.update(fore=b['fore'],closed=b['closed'],fstep=b['fstep']); torch.save(a,f'{out}_{ci:02d}.pt')
print('JOB_OK')
