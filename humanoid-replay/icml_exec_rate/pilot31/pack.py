import json,glob,zlib,base64,sys,re,os
"""pack.py part : all bl_*.json and the info logs, compact, as base85 text in parts of 20 kB"""
O={}
for f in sorted(glob.glob('bl_*.json')):
    try: z=json.load(open(f))
    except Exception: continue
    O[f[3:-5]]={k:dict(g=[float(f'{x:.4g}') for x in v['glob']],l=[float(f'{x:.4g}') for x in v['loc']],f=[round(x*16)/16 for x in v['fall']],s=v['steps'],t=round(v.get('t',0),1)) for k,v in z.items() if 'glob' in v}
L={}
for f in glob.glob('bl_i*.log')+glob.glob('i4_.log')+glob.glob('i4h_.log'):
    t=open(f).read(); m=re.findall(r'gap left.*',t); L[f]=dict(gap=m[-1] if m else '',geo=re.findall(r'^\S+ round 1 replays \d+ +\| geo +[\d.]+',t,re.M))
for f in glob.glob('bl_[LG]1*.log'): m=re.search(r'used \[(.*?)\]',open(f).read()); L[f]=m.group(1) if m else ''
s=base64.b85encode(zlib.compress(json.dumps([O,L],separators=(',',':')).encode(),9)).decode(); p=int(sys.argv[1]); n=20000; print(len(s),(len(s)+n-1)//n); print(s[p*n:(p+1)*n])
