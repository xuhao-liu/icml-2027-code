import sys
q=sys.argv[1]; L=open(f'q{q}.txt').read().split('\n'); last=[l for l in open(f'q{q}.done') if ' start ' in l][-1].split(' start ',1)[1].strip()
i=max(k for k,l in enumerate(L) if l.strip()==last); head,tail=L[:i+1],[l for l in L[i+1:] if l.strip()]
def key(l):
    for k,t in enumerate(('b2_A','b2_D','b2_s2','timeq','b2_cj','b2_tr','b2_O1','b2_O2','b2_X1','b2_B','b2_X2','b2_X3','b2_X4')):
        if ' '+t in l: return k
    return 99
if q=='2': tail.append('X=1 b2_time.log timeq.py')
s=sorted(tail,key=key); assert len(s)==len(tail); open(f'q{q}.txt','w').write('\n'.join(head+s)+'\n'); print(i,len(L),*[x[:0]+x.split('.log')[0].split()[-1] for x in s])
