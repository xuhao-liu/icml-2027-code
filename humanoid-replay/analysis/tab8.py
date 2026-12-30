"""main table, rules table and further tables -> auto.tex"""
import json,re,numpy as np
from num8 import R,G,L,O
from figs8 import groups
FIX=dict(ttco=13140,win18=3380,win40=13380)
st=lambda r,k:FIX[k] if k in FIX else (r[k]['s']['L']*r[k]['n']+r[k]['s']['G']*(len(r[k]['g'])-r[k]['n']))/len(r[k]['g'])
c_=lambda v:f'{v:,.0f}'.replace(',','{,}')
def ratio(x,a,b,q='g'):
    r=R[x]; d=np.log(r[a][q]/r[b][q]); bs=np.array([d[i].mean() for i in B[x]]); return float(np.exp(d.mean())),float(np.exp(np.quantile(bs,.05))),float(np.exp(np.quantile(bs,.95)))
B={x:groups(x) for x in R}
ROWS=[('none','Not edited'),None,('ours7','Best of three, 7 replays'),('ours20','Best of three, 20 replays'),('ours100','Best of three, 100 replays'),('const ours20',r'\quad 20 replays, constant matrix'),('const ours100',r'\quad 100 replays, constant matrix'),None,('ilc best','ILC'),('cem4',r'Whole-motion search, $4\times40$'),('cem16',r'Whole-motion search, $16\times40$'),('win18',r'Window search, $4\times18$'),('win40',r'Window search, $8\times40$'),('ttco',r'TTCO, $4\times80$')]
def rows(sel=slice(None),loc=True):
    o=[]
    for q in ROWS:
        if q is None: o.append(r'\midrule'); continue
        k,n=q; s=n
        for x in ('','_h'):
            r=R[x]
            if k not in r: s+=' & '*4; continue
            v=r[k]; s+=f" & {c_(st(r,k))} & {G(v['g'][sel]):.1f} & {G(v['l'][sel]):.1f} & {100*v['f'][sel].mean():.1f}"
        o.append(s+r'\\')
    return '\n'.join(o)
if __name__=='__main__':
    n=R['']['none']['n']; M={'FirstRows':rows()}
    H=r'''\begin{table}[ht]
\caption{First blind test, the two sets apart; global error (cm) / local error (cm) / falls (\%%).}
\label{tab:sets}\centering\footnotesize\setlength{\tabcolsep}{4pt}
\begin{tabular}{@{}lrrrr@{}}\toprule
& \multicolumn{2}{c}{HoloMotion} & \multicolumn{2}{c}{Humanoid-GPT}\\\cmidrule(lr){2-3}\cmidrule(l){4-5}
& LAFAN1, 16 & G1 Moves, 43 & LAFAN1, 16 & G1 Moves, 43\\\midrule
%s\\\bottomrule
\end{tabular}
\end{table}'''
    o=[]
    for q in [('none','Not edited'),('ours7','Best of three, 7 replays'),('ours20',r'\quad 20 replays'),('s201 ours20',r'\quad 20 replays, second seed'),('s202 ours20',r'\quad 20 replays, third seed'),('ours100',r'\quad 100 replays'),('const ours20',r'\quad 20 replays, constant matrix'),('const ours100',r'\quad 100 replays, constant matrix'),('ilc best','ILC'),('cem1',r'Whole-motion search $1\times40$'),('cem2',r'\quad $2\times40$'),('cem4',r'\quad $4\times40$'),('cem8',r'\quad $8\times40$'),('cem16',r'\quad $16\times40$'),('win18',r'Window search $4\times18$'),('win40',r'\quad $8\times40$'),('ttco',r'TTCO $4\times80$')]:
        s=q[1]
        for x in ('','_h'):
            for se in (slice(0,n),slice(n,None)):
                v=R[x].get(q[0]); s+=' & '+(f"{G(v['g'][se]):.1f} / {G(v['l'][se]):.1f} / {100*v['f'][se].mean():.1f}" if v else '')
        o.append(s)
    sel0=lambda f,p:next((v for k,v in O.get(f,{}).items() if p(k)),None)
    for n_2,f,p in ((r'Post hoc: whole-motion search $32\times40$','C64',lambda k:k.startswith('cem 32')),(r'\quad $64\times40$','C64',lambda k:k.startswith('cem 64')),(r'\quad window search $4\times18$, no final stage','Graw',lambda k:'icem:4' in k),(r'\quad window search $8\times40$, no final stage','Graw',lambda k:'icem:8' in k),(r'\quad window search $16\times80$','Gbig',lambda k:'icem:16' in k),(r'\quad TTCO $2\times40$','Gbig',lambda k:'seq:2' in k),(r'\quad TTCO $8\times160$','Gbig',lambda k:'seq:8' in k)):
        s=n_2
        for x in ('','_h'):
            v=sel0(f+x,p); s+=' & -- & '+(f"{G(np.array(v['g'])):.1f} / {G(np.array(v['l'])):.1f} / {100*np.mean(v['f']):.1f}" if v else '')
        o.append(s)
    M['SetTable']=H%'\\\\\n'.join(o)
    gm=lambda v:G(np.array(v['g'])); fl=lambda v:100*np.mean(v['f'])
    # robots
    def rob(i,x):
        a=O.get(f'P{i}{x}',{}); return dict(none=a.get('none'),ours=next((v for k,v in a.items() if k.startswith('7 1 1')),None),nom=next(iter(O.get(f'P{i}tr{x}',{}).values()),None),ilc=next((v for k,v in O.get(f'P{i}ilc{x}',{}).items() if k.endswith('best')),None),cem=next(iter(O.get(f'P{i}cem{x}',{}).values()),None))
    P={(i,x):rob(i,x) for i in range(4) for x in ('','_h')}; o=[]
    for k,n in (('none','Not edited'),('cem','Search, 8 exec.'),('ilc','ILC, 8 exec.'),('nom','Best of three, 100, nominal'),('ours',r'\textbf{Ours, 8 exec.}')):
        s=n
        for x in ('','_h'):
            for i in range(4): v=P[i,x][k]; b=v and gm(v)==min(gm(u) for u in P[i,x].values() if u); s+=' & '+((r'\textbf{%.1f}' if b else '%.1f')%gm(v) if v else '')
        o.append(s+r'\\')
    M['FirstPlantRows']='\n'.join(o); print('robots, falls:',{f'{i}{x}':{k:round(fl(v),1) for k,v in r.items() if v} for (i,x),r in P.items()}); print('ratios ours/none',[round(gm(P[k]['ours'])/gm(P[k]['none']),3) for k in P if P[k]['ours']],'ours/best other',[round(gm(P[k]['ours'])/min(gm(P[k][q]) for q in ('cem','ilc','nom') if P[k][q]),3) for k in P if P[k]['ours']])
    # ablations on G
    n_=R['']['none']['n']; sel=lambda f,p:next((v for k,v in O.get(f,{}).items() if p(k)),None); any_=lambda k:True; o=[]
    for n,g in (('Full editor',None),('Response learned with feedback',lambda x:sel('Afb'+x,any_)),('\\quad same data size, feedback off',lambda x:sel('Anf'+x,any_)),('No feedback model in the solve',lambda x:sel('Anofb'+x,any_)),('No update of the response',lambda x:sel('Avar'+x,lambda k:k.endswith('upd=0'))),('Squared errors, $\\Omega=\\mathrm{Id}$',lambda x:sel('Avar'+x,lambda k:k.endswith('irl=0'))),('No first term in \\cref{eq:joint}',lambda x:sel('Avar'+x,lambda k:k.endswith('wl=0')))):
        s=n
        for x in ('','_h'):
            if g is None: s+=f" & {G(R[x]['ours20']['g'][n_:]):.1f}"
            else: v=g(x); s+=' & '+(f'{gm(v):.1f}' if v else '')
        o.append(s+r'\\')
    M['FirstAblRows']='\n'.join(o)
    o=[]
    for n,g in (('1{,}000 windows, constant matrix',lambda x:G(R[x]['const ours20']['g'][n_:]) if 'const ours20' in R[x] else None),('30{,}000 windows',lambda x:(lambda v:gm(v) if v else None)(sel('An30k'+x,any_))),('100{,}000 windows',lambda x:(lambda v:gm(v) if v else None)(sel('An100k'+x,any_))),('300{,}000 windows',lambda x:(lambda v:gm(v) if v else None)(sel('An300k'+x,any_))),('all windows (0.9 and 1.1 million)',lambda x:G(R[x]['ours20']['g'][n_:]))):
        s=n
        for x in ('','_h'): v=g(x); s+=' & '+(f'{v:.1f}' if v else '')
        o.append(s+r'\\')
    M['FirstDataRows']='\n'.join(o)
    for k in ('FirstPlantRows','FirstAblRows','FirstDataRows'): print(M[k])
    for x in ('','_h'):
        for f in ('O','C64'): print(f+x,{k[:12]:(round(gm(v),2),round(G(np.array(v['l'])),2),round(fl(v),1),round(v['s']/len(v['g'])/(75 if f=='O' else 50))) for k,v in O.get(f+x,{}).items()})
    open('auto.tex','w').write('\n'.join('\\newcommand{\\%s}{%s}'%(k,v) for k,v in M.items())+'\n')
    for x in ('','_h'):
        print('==',x)
        riv=[k for k in ('cem16','win40','ttco') if k in R[x]]
        for a in ('ours7','ours20','ours100','const ours20','const ours100'):
            for b in riv+['none','ilc best']:
                if a in R[x] and b in R[x]: print(a,b,'g %.3f [%.3f,%.3f]'%ratio(x,a,b),'l %.3f [%.3f,%.3f]'%ratio(x,a,b,'l'),'wins',int((R[x][a]['g']<R[x][b]['g']).sum()))
