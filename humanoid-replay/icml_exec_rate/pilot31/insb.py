"""python3 insb.py gpu file pattern : inserts the lines of file before the first line after the running one that contains pattern"""
import sys,os
g,f,pat=sys.argv[1:4]; L=open(f'q{g}.txt').read().split('\n'); L=L[:-1] if L[-1]=='' else L
d=[x for x in open(f'q{g}.done') if ' start ' in x][-1].rstrip('\n').split(' start ',1)[1]; i=[i for i,x in enumerate(L) if x==d][-1]
j=[k for k in range(i+1,len(L)) if pat in L[k]][0]; new=[x for x in open(f).read().split('\n') if x.strip()]; L=L[:j]+new+L[j:]; t=f'q{g}.txt.new'; open(t,'w').write('\n'.join(L)+'\n'); os.replace(t,f'q{g}.txt'); print('running',i+1,'inserted at',j+1,len(new),'total',len(L))
