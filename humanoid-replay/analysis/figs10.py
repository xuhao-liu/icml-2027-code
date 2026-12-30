"""figures of the third blind test: data/cv10.json {tracker: {run: [steps, error, 5%, 95%]}}, data/trace10.json"""
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt, numpy as np, json, os
from figs8 import C
D=json.load(open('data/cv10.json')) if os.path.exists('data/cv10.json') else {}
def budget():
    fig,ax=plt.subplots(1,2,figsize=(3.35,1.95))
    for a,x,t in zip(ax,('m','_h'),('HoloMotion','Humanoid-GPT')):
        r=D[x]
        def curve(ks,c,m,lb,ls='-',band=True,mfc=None):
            ks=[k for k in ks if k in r]
            if not ks: return
            v=np.array([r[k] for k in ks]); a.plot(v[:,0],v[:,1],color=c,marker=m,ms=2.8,ls=ls,label=lb,zorder=3,mfc=mfc or c)
            if band and len(ks)>1: a.fill_between(v[:,0],v[:,2],v[:,3],color=c,alpha=.13,lw=0)
        curve(['cem1','cem2','cem4','cem8','cem16'],C['whole'],'s','whole-motion search'); curve(['win18','win40'],C['win'],'D','window search'); curve(['ttco'],C['ttco'],'^','TTCO',ls=''); curve(['ilc'],C['ilc'],'v','ILC',ls='')
        curve(['cm'],C['ours'],'o','model-based ILC',ls='',mfc='w'); curve(['ours7','ours20','ours50'],C['ours'],'o','ours')
        z=r['none'][1]; a.axhline(z,color='.5',lw=.7,ls=':'); a.text(.98,z,'not edited',fontsize=5.8,color='.4',ha='right',va='bottom',transform=a.get_yaxis_transform())
        lo=min(v[1] for v in r.values()); a.set_xscale('log'); a.set_yscale('log'); a.set_xlim(100,2.5e4); a.set_ylim(lo*.88,z*1.15); tk=[v for v in (5,6,8,10,15,20,30,40) if lo*.88<v<z*1.15]; a.set_yticks(tk); a.set_yticklabels([str(v) for v in tk]); a.minorticks_off(); a.set_xticks([100,1000,10000]); a.set_title(t,fontsize=7.5,pad=2); a.tick_params(length=2,pad=1.5); a.set_xlabel('steps per window',labelpad=1)
    ax[0].set_ylabel('global error (cm)',labelpad=1); h,l=ax[0].get_legend_handles_labels(); fig.legend(h[::-1],l[::-1],loc='lower center',ncol=3,fontsize=5.9,frameon=False,handlelength=1.6,columnspacing=1.0,bbox_to_anchor=(.53,-.03)); fig.subplots_adjust(left=.1,right=.985,top=.925,bottom=.32,wspace=.2); fig.savefig('fig/budget10.pdf'); plt.close(fig)
def drift():
    Z=json.load(open('data/trace10.json')); fig,ax=plt.subplots(1,2,figsize=(3.35,1.45))
    for a,x,t in zip(ax,('','_h'),('HoloMotion','Humanoid-GPT')):
        for k,c,n in (('none','0.35','not edited'),('ours',C['ours'],'Ours-50')):
            m=np.array(Z[x][k])[:,1:]; T=np.arange(1,m.shape[1]+1)*.4; a.plot(T,m[1],color=c,label=n); a.fill_between(T,m[0],m[2],color=c,alpha=.18,lw=0)
        a.set_title(t,fontsize=7.5,pad=2); a.set_xlabel('time (s)',labelpad=1); a.set_ylim(0); a.set_xlim(0,30); a.tick_params(length=2,pad=1.5)
    ax[0].set_ylabel('error (cm)',labelpad=1); ax[0].legend(fontsize=6,frameon=False,loc='upper left',handlelength=1.4,borderaxespad=.1); fig.subplots_adjust(left=.095,right=.98,top=.89,bottom=.21,wspace=.18); fig.savefig('fig/drift10.pdf'); plt.close(fig)
if __name__=='__main__':
    if D: budget()
    if os.path.exists('data/trace10.json'): drift()
