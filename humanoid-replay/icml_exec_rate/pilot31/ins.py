# ins.py queue : insert the lines of stdin right after the line that runs now
import sys
q=sys.argv[1]; t=open(f'q{q}.txt').read().rstrip('\n').split('\n'); d=[l for l in open(f'q{q}.done') if ' start ' in l][-1].split(' start ',1)[1].strip(); i=[k for k,l in enumerate(t) if l.strip()==d][-1]; L=[l.rstrip('\n') for l in sys.stdin if l.strip()]; t[i+1:i+1]=L; open(f'q{q}.txt','w').write('\n'.join(t)+'\n'); print(i,len(t),'inserted',len(L))
