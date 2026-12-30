"""the MuJoCo C setting of part A: saved commands replayed entirely on the CPU engine"""
import sys; sys.argv=['cbake.py','x']; sys.path.insert(0,'/data/private/user8/opensource/icml_exec_rate/pilot14'); from cbake import *; import json
torch.set_num_threads(16); Q=fresh(36,24,3000).cpu(); c=CTTC(24*8); r={}
for t in ('par8_40_bake0.5','ens04_80_4_bake0.5','seq04_80_40_20_bake0.5','nominal'):
    U=torch.load(f'../pilot17/n_{t}.pt',map_location='cpu'); U=torch.nn.functional.pad(U,(0,0,0,max(0,306-U.shape[1]))); g,l,f=C.score(c,Q,U); r['MuJoCo C|'+('none' if t=='nominal' else 'n_'+t)]=dict(glob=g.tolist(),loc=l.tolist(),fall=f.tolist()); json.dump(r,open('engine.json','w')); print(f'MuJoCo C {t:26s} {float(g.mean()):.2f} cm local {float(l.mean()):.2f} falls {100*float(f.mean()):.1f}%',flush=True)
print('JOB_OK')
