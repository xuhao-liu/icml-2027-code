# fitc0.py: small training sets for HoloMotion that use only AMASS groups around the unedited command (label b*100+r with r=0), so that no window depends on the preliminary matrix j0.pt; run in pilot30
s=open('fitc.py').read()
a="tr.append([x[~te] for x in P]); he.append([x[te] for x in P]); cnt+=int((~te).sum()); del P"; assert s.count(a)==1
s=s.replace(a,"kp=~te&((P[3]%100==0)|(P[3]>=1000000)); tr.append([x[kp] for x in P]); he.append([x[te] for x in P]); cnt+=int(kp.sum()); del P")
open('fitc0.py','w').write(s); print('ok')
