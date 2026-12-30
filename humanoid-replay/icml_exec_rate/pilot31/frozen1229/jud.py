"""judge saved commands (env PLANT: on a changed robot). usage: jud.py first m T out file.pt [filter]"""
import sys; A=sys.argv; sys.argv=['x']; from core5 import *; sys.argv=A
f,m,T=map(int,A[1:4]); Q=other(os.environ['SRC'],f,m,T); Q=ema(Q) if HG else Q; Z=torch.load(A[5]); O=json.load(open(A[4]+'.json')) if os.path.exists(A[4]+'.json') else {}
ks=[k for k in Z if len(A)<7 or A[6] in k]
for i in range(0,len(ks),4): k=ks[i:i+4]; O.update(judge(Q,['judged '+x for x in k],torch.stack([Z[x].to(D).float() for x in k]),[0.]*len(k),[0]*len(k),int(os.environ.get('RP','16')))); json.dump(O,open(A[4]+'.json','w'))
print('JOB_OK')
