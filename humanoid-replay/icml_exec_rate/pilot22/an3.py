"""analysis of the frozen forecast test. usage: an.py prefix design|final [design_curve.pt]    design: only the three proposals used during design are shown
windows with J0 < 0.1 m^2 (known before any search). Unit of resampling: the clip."""
import sys,glob,torch,numpy as np; torch.set_default_dtype(torch.double)
pre,mode=sys.argv[1:3]; FS=sorted(glob.glob(pre+'_*_forecast.pt')); FF=[torch.load(f) for f in FS]; MM=[torch.load(f.replace('forecast','measured')) for f in FS]; Ns=FF[0]['Ns']; FR=FF[0]['FR']; PR=['usual','half','matched']+(['legs','constant'] if mode=='final' else [p for p in ('arms','first') if p in FF[0]['F']]); K=MM[0]['Y']['usual'].shape[1]; Ns=[n for n in Ns if n<=K]; nN=len(Ns); C=len(FF)
sys.path.insert(0,'/data/private/user8/opensource/icml_exec_rate/pilot22'); from riv import order
import os
keep=[f['J0']<.1 for f in FF]
if os.environ.get('ORIG'):
    OO=[torch.load(f.replace(pre+'_',os.environ['ORIG']+'_',1)) for f in FS]; keep=[k&(o['J0']<.1)&((f['J0']/o['J0']).log().abs()<.1) for k,o,f in zip(keep,OO,FF)]; print('start costs that differ from the measured run:',[int((~((f['J0']/o['J0']).log().abs()<.1)).sum()) for o,f in zip(OO,FF)])
if os.environ.get('MASK'):
    OO=[torch.load(f.replace(pre+'_',os.environ['MASK']+'_',1)) for f in FS]; keep=[k&(o['J0']<.1)&((f['J0']/o['J0']).log().abs()<.1) for k,o,f in zip(keep,OO,FF)]
rng=np.random.default_rng(0); BT=[rng.integers(0,C,C) for _ in range(4000)]; D={}
for p in PR:
    for nm in [n for n in ('model','free','two','curve','twoe','curvee') if n in FF[0]['F']['usual']]: D[p,nm]=np.stack([f['F'][p][nm][k][:,:nN].double().mean(0).numpy() for f,k in zip(FF,keep)])
    D[p,'meas']=np.stack([order(y['Y'][p][k].double(),Ns).mean(0).numpy() for y,k in zip(MM,keep)])
J0=np.array([float(f['J0'][k].mean()) for f,k in zip(FF,keep)]); nw=np.array([int(k.sum()) for k in keep]); print('clips',C,'windows kept',nw.sum(),'start cost cm^2',round(1e4*(J0*nw).sum()/nw.sum(),1)); wm=lambda a,i=slice(None):(a[i]*nw[i][:,None]).sum(0)/nw[i].sum()
if mode=='design': torch.save({p:(wm(D[p,'meas'])/((J0*nw).sum()/nw.sum())) for p in PR},pre+'_curve.pt')
dc=torch.load(sys.argv[3],weights_only=False) if len(sys.argv)>3 else None
if dc is not None:
    for p in PR: D[p,'rescaled']=J0[:,None]*(dc[p] if p in dc else dc['usual'])[None,:nN]
names=[n for n in ('model','free','two','curve','twoe','curvee') if n in FF[0]['F']['usual']]+(['rescaled'] if dc is not None else [])
print('best-of-N, forecast / measured (mean cost over all windows)   N',Ns); LE={n:[] for n in names}
for p in PR:
    print(f'  {p:9s} measured cm^2   ',' '.join(f'{1e4*x:6.1f}' for x in wm(D[p,"meas"])))
    for nm in names:
        r=wm(D[p,nm])/wm(D[p,'meas']); LE[nm].append(np.log(r)); lo,hi=np.quantile([wm(D[p,nm],i)/wm(D[p,'meas'],i) for i in BT[:1000]],[.025,.975],axis=0); print(f'  {p:9s} {nm:9s} ratio ',' '.join(f'{x:6.2f}' for x in r),(' | 95% '+' '.join(f'{a:.2f}-{b:.2f}' for a,b in zip(lo,hi))) if nm=='model' else '')
for nm in names: a=np.concatenate(LE[nm]); print(f'A1/A2 {nm:9s} cells {len(a)} worst ratio {np.exp(a[np.abs(a).argmax()]):.3f} mean |log error| {np.abs(a).mean():.3f}   by proposal',' '.join(f'{p}:{np.abs(b).mean():.3f}' for p,b in zip(PR,LE[nm])))
cl={nm:np.stack([np.abs(np.log(D[p,nm]/D[p,'meas'])).mean(1) for p in PR],1) for nm in names}
print('A3 single clips, mean |log error|:',' '.join(f'{n}:{cl[n].mean():.3f}' for n in names))
for nm in names[1:]:
    for lab,ix in (('all',slice(None)),('last two shapes',slice(3,5)),('correlated shapes matched+'+PR[4],[2,4])):
        if len(PR)<5 and lab!='all': continue
        d=(cl[nm][:,ix]-cl['model'][:,ix]).mean(1); print(f'   gain over {nm} ({lab}) {d.mean():.3f} [{np.quantile([d[i].mean() for i in BT],.025):.3f}, {np.quantile([d[i].mean() for i in BT],.975):.3f}]')
# improvement relative to N=1
imp={nm:np.concatenate([np.log((wm(D[p,nm])[0]/wm(D[p,nm])[1:])/(wm(D[p,'meas'])[0]/wm(D[p,'meas'])[1:])) for p in PR]) for nm in names}; print('gain from N=1, mean |log error|:',' '.join(f'{n}:{np.abs(v).mean():.3f}' for n,v in imp.items()))
# budgets: bits = -log2 of the pooled chance (over windows) that one draw reaches the target
print('D budget: bits = -log2 P(a draw reaches the target), pooled over windows; targets = fraction of the unedited cost',FR); E8={}; EB={n:[] for n in [n for n in ('p_rate','p_refined','p_draws','p_free','p_two','p_twoe') if n in FF[0]['F']['usual']]}
for p in PR:
    m_=np.stack([np.stack([(y['Y'][p][k].double()<=f['J0'][k][:,None].double()*fr).double().mean().item() for fr in FR]) for y,f,k in zip(MM,FF,keep)]); mb=-np.log2(np.maximum(wm(m_),1e-12)); print(f'  {p:9s} measured '+' '.join(f'{x:5.2f}' for x in mb))
    for nm in EB: fb=-np.log2(np.maximum(wm(np.stack([f['F'][p][nm][k].double().mean(0).numpy() for f,k in zip(FF,keep)])),1e-12)); EB[nm].append(np.where(mb<np.log2(K)+4,fb-mb,np.nan)); E8.setdefault(nm,[]).append(np.where(mb<=8,fb-mb,np.nan)); print(f'  {p:9s} {nm:9s}'+' '.join(f'{x:5.2f}' for x in fb))
for nm in E8: a=np.concatenate(E8[nm]); print(f'   D rule: cells up to 8 measured bits: {nm:9s} n {np.isfinite(a).sum()} mean |error| {np.nanmean(np.abs(a)):.2f} worst {a[np.nanargmax(np.abs(a))]:.2f}')
for nm in EB: a=np.concatenate(EB[nm]); print(f'   {nm:9s} mean |error| in doublings {np.nanmean(np.abs(a)):.2f} worst {np.nanmax(np.abs(a)):.2f}')
# per window budget to 50% success
for nm in [n for n in ('p_refined','p_free','p_two','p_twoe') if n in FF[0]['F']['usual']] if False else [n for n in ('p_rate','p_refined','p_draws','p_free','p_two','p_twoe') if n in FF[0]['F']['usual']]:
    x=[];y=[]
    for p in PR:
        for f,mm,k in zip(FF,MM,keep):
            q=(mm['Y'][p][k].double()[:,:,None]<=f['J0'][k][:,None,None].double()*torch.tensor(FR)).double().mean(1); ok=(q>=8/K)&(q<.5); x.append(torch.log2(f['F'][p][nm][k].double().clamp(min=1e-9))[ok]); y.append(torch.log2(q[ok]))
    x,y=torch.cat(x),torch.cat(y); print(f'   single windows with 1 to {np.log2(K/8):.0f} measured bits: {nm} n {len(x)} median |error| {float((x-y).abs().median()):.2f} doublings, correlation {float(torch.corrcoef(torch.stack((x,y)))[0,1]):.2f}')
S=np.stack([m['step'][k].double().mean(0).numpy() for m,k in zip(MM,keep)]); print('B one step from the measured error, damping 1e-4 3e-4 1e-3: cost cm^2',' '.join(f'{1e4*x:.1f}' for x in wm(S)))
for p in PR[:3]:
    for N in (32,64,128,256,512,1024):
        if N in Ns: j=Ns.index(N); d=S[:,0]-D[p,'meas'][:,j]; f=lambda i:(d[i]*nw[i]).sum()/nw[i].sum(); print(f'   step minus best of {N} ({p}): {1e4*f(np.arange(C)):.2f}, one-sided 95% upper {1e4*np.quantile([f(i) for i in BT],.95):.2f}')
