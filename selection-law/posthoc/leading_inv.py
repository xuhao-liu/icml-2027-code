"""leading_inv.py PART NPARTS : after the test. Size of the leading error term of formula (iii) on every scored inverse setting, and the error of the law once that term is added."""
import sys,os
P=os.path.dirname(os.path.abspath(__file__)); s=open(P+'/valid.py').read(); s=s.replace("PER=int(sys.argv[3])","from leading import coef; PER=10**9; sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))") if False else s
import re
sys.path.insert(0,P); sys.argv=sys.argv[:3]+['100000']
s=s.replace("exact2(t,u2,v)/L2,lnF(np.array([t]),u2,v,161)[0]/L2,","*__import__('leading').coef(t,u2,v),").replace("/v/v_{part}","/v/lead_{part}")
exec(compile(s,'leading_inv','exec'),{'__file__':P+'/valid.py','__name__':'x'})
