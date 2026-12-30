# builds refL3.py (test S, frozen residual), refL4.py (test S, recalibrated), refT3.py (test T, frozen) and refT4.py (test T, recalibrated); run in pilot30 after copying refL3_fc.py there
import re
fcn=open('refL3_fc.py').read()
for src,dst in (('refL.py','refL3.py'),('refL2.py','refL4.py')):
    s=open(src).read(); a=s.index('def fc(cx,A,e0,R,gm):'); b=s.index('for ci in range(m):',a); open(dst,'w').write(s[:a]+fcn+s[b:])
# test T: specT.py is hashed, so refT.py patches its source in memory; swap the line that defines closed1
t=open('refT.py').read(); k="s=open('/data/private/user8/opensource/icml_exec_rate/pilot30/specT.py').read();"; assert t.count(k)==1
patch=k+""" L_=[l for l in s.split('\\n') if "['def closed1('" in l]; assert len(L_)==1; s=s.replace(L_[0],"exec(open(P0+'pilot30/refL3_fc.py').read().replace('def fc(','def closed1(').replace('def closed1(','@torch.no_grad()\\\\ndef closed1(',1))");"""
t4=t.replace(k,patch); open('refT4.py','w').write(t4)
c="noise0=noise\n"; assert t4.count(c)==1; open('refT3.py','w').write(t4.replace(c,"c_=1.; noise0=noise\n"))
print('ok')
