"""tables of the second blind test -> auto9.tex"""
import json,numpy as np
from num9 import D,R,G,ratio
c_=lambda v:f'{v:,.0f}'.replace(',','{,}')
for x in R:
    for k,v in D.get('Avar'+x,{}).items():
        if k.startswith('24 1 2') and 'up=4' in k: R[x]['up4 ours50']=dict(g=np.array(v['g']),l=np.array(v['l']),f=np.array(v['f']),s=v['s']/4500,t=v['t'])
for x in R:
    s=[R[x][k] for k in ('ours20','s201 ours20','s202 ours20') if k in R[x]]; R[x]['pool']=dict(g=np.exp(np.mean([np.log(v['g']) for v in s],0)),l=np.exp(np.mean([np.log(v['l']) for v in s],0)),f=np.mean([v['f'] for v in s],0),s=np.mean([v['s'] for v in s]),t=0)
ROWS=[('none','Not edited'),None,('ours7',r'\textbf{Ours-7}'),('ours20',r'\textbf{Ours-20}'),('ours50',r'\textbf{Ours-50}'),('const ours50','Ours-50, constant matrix'),None,('v1_20','Best of three candidates, 20 replays'),('v1_100','Best of three candidates, 100 replays'),('ilc best','ILC, 20 replays'),('cem16',r'Whole-motion search, $16\times40$'),('win40',r'Window search, $8\times40$'),('ttco',r'TTCO, $4\times80$'),('ttco8',r'TTCO, $8\times160$ (no rule)')]
def cell(v): return f" & {c_(v['s'])} & {G(v['g']):.1f} & {G(v['l']):.1f} & {100*v['f'].mean():.1f}"
def rows(rs):
    o=[]
    for q in rs:
        if q is None: o.append(r'\midrule'); continue
        if not any(q[0] in R[x] for x in ('','_h')): continue
        s=q[1]
        for x in ('','_h'): s+=cell(R[x][q[0]]) if q[0] in R[x] else ' & '*4
        o.append(s+r'\\')
    return '\n'.join(o)
gm=lambda v:G(v['g']); fl=lambda v:100*np.mean(v['f']); sel=lambda f,p=lambda k:True:next((v for k,v in D.get(f,{}).items() if p(k)),None)
M={'MainRows':rows(ROWS)}
M['MoreRows']=rows([('const ours20','Ours-20, constant matrix'),('s201 ours20','Ours-20, second seed'),('s202 ours20','Ours-20, third seed'),('s201 ours50','Ours-50, second seed'),('s202 ours50','Ours-50, third seed'),('up4 ours50','Ours-50, damping raised after failed rounds'),('ours100','100 replays, 49 rounds'),('ours20s','20 replays, one per command'),('ours50s','50 replays, one per command'),None,('cem1',r'Whole-motion search, $1\times40$'),('cem2',r'\quad $2\times40$'),('cem4',r'\quad $4\times40$'),('cem8',r'\quad $8\times40$'),('win18',r'Window search, $4\times18$'),('win80',r'\quad $16\times80$')])
# robots
def rob(i,x): return dict(none=sel(f'P{i}{x}',lambda k:k=='none'),ours=sel(f'P{i}{x}',lambda k:k.startswith('7 1 1')),nom=sel(f'P{i}tr{x}'),ilc=sel(f'P{i}ilc{x}',lambda k:k.endswith('best')))
P={(i,x):rob(i,x) for x in ('','_h') for i in (4,5,6)}; o=[]
for k,n in (('none','Not edited'),('ilc','ILC, 8 exec.'),('nom','Ours-50, nominal'),('ours',r'\textbf{Ours, 8 exec.}')):
    s=n
    for x in ('','_h'):
        for i in (4,5,6): v=P[i,x][k]; b=v and gm(v)==min(gm(u) for u in P[i,x].values() if u); s+=' & '+((r'\textbf{%.1f}' if b else '%.1f')%gm(v) if v else '')
    o.append(s+r'\\')
M['PlantRows']='\n'.join(o); print('falls of the robots',{f'{i}{x}':{k:round(fl(v),1) for k,v in r.items() if v} for (i,x),r in P.items()}); print('ours/none',[round(gm(r['ours'])/gm(r['none']),3) for r in P.values() if r['ours']],'ours/best other',[round(gm(r['ours'])/min(gm(r[k]) for k in ('ilc','nom') if r[k]),3) for r in P.values() if r['ours']])
A=lambda tail:(lambda x:sel('Avar'+x,lambda k:k.startswith('9 1 2') and tail in k))
ab=[('Full editor, three seeds',lambda x:R[x].get('pool')),('Best of three candidates',lambda x:R[x].get('v1_20')),('Damping raised after failed rounds',A('up=4')),('Response learned with feedback',lambda x:sel('Afb'+x)),(r'\quad same data size, feedback off',lambda x:sel('Anf'+x)),('No feedback model in the solve',lambda x:sel('Anofb'+x)),('No update of the response',A('upd=0')),(r'Squared errors, $\Omega=\mathrm{Id}$',A('irl=0')),('No first term in \\cref{eq:joint}',A('wl=0'))]
def two(rs):
    o=[]
    for n,g in rs:
        s=n
        for x in ('','_h'): v=g(x); s+=' & '+(f'{gm(v):.1f} & {G(v["l"]):.1f}' if v else ' & ')
        o.append(s+r'\\')
    return '\n'.join(o)
M['AblRows']=two(ab); M['DataRows']=two([(r'1{,}000 windows, constant matrix',lambda x:R[x].get('const ours20')),(r'30{,}000 windows',lambda x:sel('D30'+x)),(r'100{,}000 windows',lambda x:sel('D100'+x)),(r'300{,}000 windows',lambda x:sel('D300'+x)),('all windows, three seeds',lambda x:R[x].get('pool'))])
if __name__=='__main__':
    open('auto9.tex','w').write('\n'.join('\\newcommand{\\%s}{%s}'%(k,v) for k,v in M.items())+'\n')
    for k,v in M.items(): print(k); print(v)
    for x in ('','_h'):
        print('==',x or 'holo')
        for a in ('ours7','ours20','pool','ours50','const ours20','const ours50','v1_20','v1_100','s201 ours20','s202 ours20','s201 ours50','s202 ours50','up4 ours50','ours100','ours20s','ours50s'):
            for b in ('win40','win80','ttco','ttco8','cem16','v1_20','v1_100','ilc best','none'):
                if a in R[x] and b in R[x] and a!=b: print(f'{a:13s} {b:9s} g %.3f [%.3f,%.3f]'%ratio(x,a,b),'l %.3f [%.3f,%.3f]'%ratio(x,a,b,'l'),'wins',int((R[x][a]['g']<R[x][b]['g']).sum()))
        for n,g in ab[1:]+[('cj=.3',A('cj=.3')),('D30',lambda x:sel('D30'+x)),('D100',lambda x:sel('D100'+x)),('D300',lambda x:sel('D300'+x))]:
            v=g(x)
            if v: print(f'{n:40s} g %.3f [%.3f,%.3f]'%ratio(x,v,'pool'),'l %.3f [%.3f,%.3f]'%ratio(x,v,'pool','l'),'falls',round(fl(v),1))
        for k,v in D.get('O'+x,{}).items(): print('set O',k[:8],round(gm(v),2),round(G(v['l']),2),round(fl(v),1),round(v['s']/len(v['g'])/75))
