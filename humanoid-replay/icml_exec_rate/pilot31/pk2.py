"""compact pack of the b2_* results. usage: pk2.py part  -> prints one 7,600 character part of the base85 text between EKSTARTi and EKEND"""
import json,glob,zlib,base64,sys,os,hashlib
i=int(sys.argv[1]); f_='/dev/shm/b2pack.txt'
if i==0 or not os.path.exists(f_):
    D={}
    for f in sorted(glob.glob('b2_*.json')):
        z=json.load(open(f)); D[f[3:-5]]={k.replace('mb=1,irl=1,wg=3,r=.5,upd=3,lam=.003,cj=1,up=1','F'):dict(g=[round(v,2) for v in q['glob']],l=[round(v,2) for v in q['loc']],f=[round(16*v) for v in q['fall']],s=int(q['steps']),t=round(q['t'],1)) for k,q in z.items()}
    s=base64.b85encode(zlib.compress(json.dumps(D,separators=(',',':')).encode(),9)).decode(); open(f_,'w').write(s)
s=open(f_).read(); n=-(-len(s)//7600); print('parts',n,'len',len(s),hashlib.md5(s.encode()).hexdigest()); print(f'EKSTART{i:02d}\n{s[7600*i:7600*i+7600]}\nEKEND')