"""delta pack: files that the local copy does not have yet, 3 significant digits"""
import json,zlib,base64,sys,os
n='P3 P3ilc P3cem P3tr O Afb Anf Anofb Avar An30k An100k An300k An100k_h An300k_h C64 C64_h Gbig Gbig_h Graw Graw_h Awg Awg_h Gcpu Gcpu_h'.split(); O={}
for f in n:
    p=f'bl_{f}.json'
    if not os.path.exists(p): print('missing',f); continue
    z=json.load(open(p)); O[f]={k:dict(g=[float(f'{x:.3g}') for x in v['glob']],l=[float(f'{x:.3g}') for x in v['loc']],f=[round(x*16) for x in v['fall']],s=v['steps'],t=round(v.get('t',0),1)) for k,v in z.items() if 'glob' in v}
s=base64.b85encode(zlib.compress(json.dumps(O,separators=(',',':')).encode(),9)).decode(); open('/tmp/pk2.txt','w').write(s); print(len(s))
