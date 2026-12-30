import json,sys,math
# cmp.py n file.json ... : geo over the first n clips
n=int(sys.argv[1]); g=lambda x:math.exp(sum(math.log(v) for v in x)/len(x))
for f in sys.argv[2:]:
    for k,v in json.load(open(f)).items(): print(f'{f[:-5]:8s} {k[-62:]:62s} | {g(v["glob"][:n]):6.2f} | {g(v["loc"][:n]):5.2f} | {100*sum(v["fall"][:n])/n:5.1f}% | steps {v["steps"]/(len(v["glob"])*T) if (T:=(49 if 1 else 0)) else 0:7.0f}')
