import sys,glob,torch,numpy as np
for f in sorted(glob.glob(sys.argv[1]+'_[0-9][0-9].pt')):
    a=torch.load(f,weights_only=False); ok=a['J0']<.1; r=a['rec'][(16,1.)]; m,o=r['meas'][ok].mean(0),r['fore'][ok].mean(0); print(f[-5:-3],'windows',int(ok.sum()),'start',round(1e4*float(a['J0'][ok].mean()),1),'k=16 spread 1, measured/forecast cm^2 at N=1,8,64,512:',' '.join(f'{1e4*float(m[i]):.0f}/{1e4*float(o[i]):.0f}' for i in (0,3,6,9)))
