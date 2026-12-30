import sys,glob,torch,numpy as np
F=[torch.load(f,weights_only=False) for f in sorted(glob.glob(sys.argv[1]+'_[0-9][0-9].pt'))]; ok=[a['J0']<.1 for a in F]; cat=lambda f:torch.cat([f(a)[o].float() for a,o in zip(F,ok)]).numpy(); J=cat(lambda a:a['J0']); ST=cat(lambda a:a['step']/a['J0'][:,None]); print(sys.argv[1],'windows',len(J),'step leaves',ST.mean(0).round(3),'step gain/cos vs learned response, median',np.median(cat(lambda a:a['stepgain']),0).round(2),np.median(cat(lambda a:a['stepcos']),0).round(2))
def nst(c,t):
    x=np.log(c); y=np.log(t)
    for i in range(len(c)-1):
        if x[i]>=y>=x[i+1]: return i+(x[i]-y)/(x[i]-x[i+1])
    return 0. if y>x[0] else 99.
Q=list(F[0]['cur']); names=list(F[0]['cur'][Q[0]]); print('bits; fore = frozen forecast, pred = same with 1024 draws, gain = one measured gain per window, B = measured linear map, Bmu = + measured mean, Bmures = + measured residuals reshuffled, nores = no residual'); print('  k tau ',' '.join(f'{n:>7s}' for n in names),'| total linear quad residual repeat (cm^2, mean) | forecast linear residual | gain cos medians | shift of the mean along e0, size/start')
for q in Q:
    i=0 if q[0]==4 else 1; c=[nst(cat(lambda a:a['cur'][q][n]/a['J0'][:,None]).mean(0),ST[:,i].mean()) for n in names]; s=lambda n:cat(lambda a:a['st'][q][n]); M=lambda n:1e4*s(n).mean(); print(f'  {q[0]} {q[1]:+.0f}  ',' '.join(f'{v:7.2f}' for v in c),f"| {M('tot'):6.1f} {M('lin'):6.1f} {M('quad'):5.1f} {M('tot')-M('lin')-M('quad'):5.1f} {M('rep'):5.2f} | {M('plin'):6.1f} {M('pres'):6.1f} | {np.median(s('gain')):.2f} {np.median(s('cos')):.2f} | {np.mean(s('shift')):+.2f} {np.mean(s('shift2')/J):.2f}")
for q in ((8,-1.),(8,1.)): print(q,'variance per direction, measured / forecast:',np.median(cat(lambda a:a['st'][q]['dirB'])/cat(lambda a:a['st'][q]['dirP']),0).round(2))
print('rival, share of the start cost left, by directions x probe size'); RV=F[0]['rival']
for nd in (4,8,12): print('  ',2*nd,'scores',{r:round(float(cat(lambda a:a['rival'][(n,r)]/a['J0']).mean()),3) for n,r in RV if n==nd})
