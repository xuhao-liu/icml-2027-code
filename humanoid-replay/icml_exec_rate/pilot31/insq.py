"""python3 insq.py gpu file : puts the lines of file right after the line that runs now in q{gpu}.txt (atomic replace; queue.sh reads by line number, so only lines after the running one may move)"""
import sys,os
g,f=sys.argv[1:3]; L=open(f'q{g}.txt').read().split('\n'); L=L[:-1] if L[-1]=='' else L
d=[x for x in open(f'q{g}.done') if ' start ' in x][-1].rstrip('\n').split(' start ',1)[1]; ix=[i for i,x in enumerate(L) if x==d]; assert ix,d; i=ix[-1]
new=[x for x in open(f).read().split('\n') if x.strip()]; L=L[:i+1]+new+L[i+1:]; t=f'q{g}.txt.new'; open(t,'w').write('\n'.join(L)+'\n'); os.replace(t,f'q{g}.txt'); print('running line',i+1,'inserted',len(new),'total',len(L),'left',len(L)-i-1)
