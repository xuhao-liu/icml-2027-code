"""tab10.py with the ablation rows averaged over the seeds that are finished (read from the logs, geometric means)"""
import re,os,subprocess,sys,numpy as np
t=subprocess.run([sys.executable,'tab10.py'],capture_output=True,text=True).stdout
F={1:'fb',2:'nf',3:'nofb'}; A={}
for x in ('','_h'):
    for s in ('','s201','s202'):
        for i in range(1,7):
            f=f'b3_A{i}{s}{x}.log'
            if not os.path.exists(f): continue
            for l in open(f,errors='replace'):
                m=re.search(r'geo\s+([\d.]+).*?local\s+([\d.]+) \| falls\s+([\d.]+)',l)
                if not m or l.startswith('none'): continue
                k=F.get(i) or (re.search(r'ab=(\w+)',l) or [0,'?'])[1]; A.setdefault((k,x),{})[s or 's100']=[float(v) for v in m.groups()]
lab={'fb':'Response learned with feedback','nf':r'\quad same data size, feedback off','nofb':'No feedback model in the solve','upd':'No update of the response','js':'No shrinkage','lam':r'Constant $\lambda$','rf':'No repeated replays','kp':'Commands rated by the mean','irl':r'Squared errors, $\Omega=\mathrm{Id}$','wl':r'No first term in \cref{eq:joint}'}
M={k:np.array(list(v.values())) for k,v in A.items()}
def two(k,x):
    v=M.get((k,x)); return ' & & ' if v is None else ' & %.1f & %.1f'%tuple(np.exp(np.log(v[:,:2]).mean(0)))
for k,n in lab.items():
    row=n+two(k,'')+two(k,'_h')+r'\\'; t='\n'.join(row if l.startswith(n+' &') else l for l in t.split('\n'))
if len(sys.argv)>1: print(t)
for (k,x),v in sorted(M.items()): print('%-5s %-3s seeds %d  geo %.3f  local %.3f  falls %.2f'%(k,x or 'm',len(v),*np.exp(np.log(v[:,:2]).mean(0)),v[:,2].mean()),A[k,x].keys() if len(v)<3 else '',v[:,0].tolist())