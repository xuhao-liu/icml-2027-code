import json,sys
# falls.py file::substring ... : per clip glob/fall
C=[]
for a in sys.argv[1:]:
    f,s=a.split('::'); z=json.load(open(f)); k=[x for x in z if s in x][0]; C.append(z[k]); print(k)
n=min(len(c['glob']) for c in C)
for i in range(n):
    if any(c['fall'][i]>0 for c in C): print(i,*(f"{c['glob'][i]:7.1f}/{100*c['fall'][i]:3.0f}" for c in C))
print('mean falls',[round(100*sum(c['fall'][:n])/n,1) for c in C])
