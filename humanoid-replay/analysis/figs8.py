"""figures of the new version"""
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt, numpy as np, re, json
from num8 import R,G,L,O
plt.rcParams.update({'font.size':7,'font.family':'serif','mathtext.fontset':'cm','axes.linewidth':.6,'lines.linewidth':1.1,'pdf.fonttype':42,'axes.spines.top':False,'axes.spines.right':False})
C=dict(ours='#c0392b',const='#e59866',whole='#2471a3',win='#148f77',ttco='#7d3c98',ilc='#7f8c8d')
rg=np.random.default_rng(0)
def groups(x):
    n=R[x]['none']['n']; nm=NAMES[:n]; g=nm+[f'g{i}' for i in range(len(R[x]['none']['g'])-n)]; u,gi=np.unique(g,return_inverse=True); mem=[np.flatnonzero(gi==i) for i in range(len(u))]; r=np.random.default_rng(0); return [np.concatenate([r.choice(mem[i],len(mem[i])) for i in r.integers(0,len(u),len(u))]) for _ in range(2000)]
NAMES=json.load(open('data/names.json'))
def budget():
    fig,ax=plt.subplots(1,2,figsize=(3.35,2.1))
    for a,x,t in zip(ax,('','_h'),('HoloMotion','Humanoid-GPT')):
        r=R[x]; B=groups(x); st=lambda k:(r[k]['s']['L']*r[k]['n']+r[k]['s']['G']*(len(r[k]['g'])-r[k]['n']))/len(r[k]['g'])
        def curve(ks,c,m,lb,ls='-',band=True):
            ks=[k for k in ks if k in r]
            if not ks: return
            X=[st(k) for k in ks]; Y=[G(r[k]['g']) for k in ks]; a.plot(X,Y,color=c,marker=m,ms=2.8,ls=ls,label=lb,zorder=3)
            if band and len(ks)>1: q=np.array([[np.exp(np.log(r[k]['g'][i]).mean()) for i in B] for k in ks]); a.fill_between(X,np.quantile(q,.05,1),np.quantile(q,.95,1),color=c,alpha=.13,lw=0)
        curve(['cem1','cem2','cem4','cem8','cem16'],C['whole'],'s','whole-motion search'); curve(['win18','win40'],C['win'],'D','window search',band=False); curve(['ttco'],C['ttco'],'^','TTCO',ls=''); curve(['ilc best'],C['ilc'],'v','ILC',ls='')
        curve(['const ours20','const ours100'],C['const'],'o','ours, constant matrix','--',band=False); curve(['ours7','ours20','ours100'],C['ours'],'o','ours')
        a.axhline(G(r['none']['g']),color='k',lw=.6,ls=':'); a.set_xscale('log'); a.set_yscale('log'); a.set_title(t,fontsize=7.5,pad=2); a.set_xlabel('simulator steps per window',labelpad=1)
        lo=min(G(v['g']) for v in r.values()); hi=G(r['none']['g']); tk=[v for v in (4,5,6,8,10,12,15,20,25,30,40,50) if lo*.85<=v<=hi*1.1]; a.set_yticks(tk); a.set_yticklabels([str(v) for v in tk]); a.minorticks_off(); a.set_ylim(lo*.85,hi*1.12); a.tick_params(length=2,pad=1.5)
    ax[0].set_ylabel('global error (cm)',labelpad=1); h,l=ax[0].get_legend_handles_labels(); fig.legend(h,l,loc='lower center',ncol=3,fontsize=6,frameon=False,handlelength=1.6,columnspacing=1.,bbox_to_anchor=(.52,-.03)); fig.subplots_adjust(left=.095,right=.995,top=.93,bottom=.29,wspace=.2); fig.savefig('fig/budget8.pdf'); plt.close(fig)
def info():
    rows=[('vec','all 420'),('J8','8 projections'),('J4','4 projections'),('J2','2 projections'),('J1','1 projection'),('R4','4 random projections'),('off','offset at the start only'),None]
    fig,a=plt.subplots(figsize=(3.35,2.0)); ys=0; T=[]; 
    D={}
    for x,f in (('','bl_i.log'),('_h','bl_i_h.log')):
        l=L[f]['gap'].split('(median over motions) ')[1].split(); D[x]=dict(zip(l[::2],map(float,l[1::2])))
    sc=lambda d,p:min(v for k,v in d.items() if re.match(p,k)); rows=[('signed: '+n,D['']['%s'%k],D['_h'][k]) for k,n in (('J1','1 projection'),('J2','2 projections'),('J4','4 projections'),('J8','8 projections'),('vec','all 420 numbers'),('R4','4 random projections'))]+[('scored: 16 more replays',sc(D[''],r's16'),sc(D['_h'],r's16')),('scored: 64 more replays',sc(D[''],r's64'),sc(D['_h'],r's64')),('scored per motion: 64 more',sc(D[''],r'S64'),sc(D['_h'],r'S64'))]
    for i,(n,u,v) in enumerate(rows): a.plot([min(max(u,1e-3),1.6)],[-i],'o',color=C['ours'],ms=4,mfc=C['ours'] if 1e-3<u<1.6 else 'w',clip_on=False,zorder=4); a.plot([min(max(v,1e-3),1.6)],[-i+(.16 if u>1 and v>1 else 0)],'D',color=C['whole'],ms=3.6,mfc=C['whole'] if 1e-3<v<1.6 else 'w',clip_on=False,zorder=4); a.axhline(-i,color='.9',lw=.5,zorder=0)
    a.set_yticks([-i for i in range(len(rows))]); a.set_yticklabels([r[0] for r in rows]); a.set_xscale('log'); a.set_xlim(7e-4,1.6); a.set_xticks([1e-3,1e-2,1e-1,1]); a.set_xticklabels([r'$\leq$0.1%','1%','10%','100%']); a.set_xlabel('missed share of the reduction',labelpad=1); a.plot([],[],'o',color=C['ours'],ms=4,label='HoloMotion'); a.plot([],[],'D',color=C['whole'],ms=3.6,label='Humanoid-GPT'); a.legend(fontsize=6,frameon=False,loc='lower left',handletextpad=.2); a.tick_params(length=2,pad=1.5); fig.subplots_adjust(left=.455,right=.975,top=.985,bottom=.165); fig.savefig('fig/info8.pdf'); plt.close(fig)
def theory():
    Z=json.load(open('data/xfig.json')); fig,ax=plt.subplots(1,2,figsize=(3.35,1.65),sharey=True)
    for a,x,t in zip(ax,('','_h'),('HoloMotion','Humanoid-GPT')):
        z=Z.get(x) or Z['']; R0=z['R0']; N=np.array(z['N']); q=np.array(z['q']); a.plot(N,z['ranked'],color=C['whole'],label='selected'); n=np.geomspace(1,5000,200); a.plot(n,2**(-2*n/R0),color=C['whole'],ls='--',lw=.8)
        a.plot(q+1,z['scored'],color=C['win'],marker='D',ms=2.2,label='scored'); k=np.arange(1,65); a.plot(k+1,z['tail'][1:65],color=C['win'],ls='--',lw=.8)
        r=[1,2,4,8,16]; a.plot([1]*len(r),[z['tail'][i] for i in r],ls='',marker='o',ms=3,color=C['ours'],label='signed: 1, 2, 4, ... numbers per window',zorder=4,clip_on=False)
        for i in r: a.annotate(f'{i}',(1,z['tail'][i]),xytext=(-3.5,0),textcoords='offset points',ha='right',va='center',fontsize=5.2,color=C['ours'])
        a.plot([1],[0],marker='o',ms=3,color=C['ours'],zorder=4,clip_on=False); a.annotate('all',(1,0),xytext=(-3.5,2),textcoords='offset points',ha='right',va='center',fontsize=5.2,color=C['ours'])
        a.set_xscale('log'); a.set_xlim(.3,5000); a.set_ylim(0,1.02); a.set_xticks([1,10,100,1000]); a.set_xticklabels(['1','10','100','1000']); a.minorticks_off(); a.set_title(t,fontsize=7.5,pad=2); a.set_xlabel('replays read',labelpad=1); a.tick_params(length=2,pad=1.5)
    ax[0].set_ylabel('reducible cost left',labelpad=1); h,l=ax[0].get_legend_handles_labels(); fig.legend(h[::-1],l[::-1],loc='lower center',ncol=3,fontsize=5.9,frameon=False,handlelength=1.5,columnspacing=1.0,bbox_to_anchor=(.52,-.03)); fig.subplots_adjust(left=.105,right=.99,top=.915,bottom=.295,wspace=.1); fig.savefig('fig/theory8.pdf'); plt.close(fig)
def drift():
    Z=json.load(open('data/trace.json')); fig,ax=plt.subplots(1,2,figsize=(3.35,1.5))
    for a,x,t in zip(ax,('','_h'),('HoloMotion','Humanoid-GPT')):
        for k,c,n in (('none','0.35','not edited'),('ours',C['ours'],'Ours-100')):
            m=np.array(Z[x][k])[:,1:]; T=np.arange(1,m.shape[1]+1)*.4; a.plot(T,m[1],color=c,label=n); a.fill_between(T,m[0],m[2],color=c,alpha=.18,lw=0)
        a.set_title(t,fontsize=7.5,pad=2); a.set_xlabel('time (s)',labelpad=1); a.set_ylim(0); a.set_xlim(0,20); a.tick_params(length=2,pad=1.5)
    ax[0].set_ylabel('error (cm)',labelpad=1); ax[0].legend(fontsize=6,frameon=False,loc='upper left',handlelength=1.4,borderaxespad=.1); fig.subplots_adjust(left=.095,right=.98,top=.9,bottom=.2,wspace=.18); fig.savefig('fig/drift8.pdf'); plt.close(fig)
if __name__=='__main__':
    import os
    budget(); info()
    if os.path.exists('data/xfig.json'): theory()
    if os.path.exists('data/trace.json'): drift()
