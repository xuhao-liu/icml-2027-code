"""unedited error and falls of the changed robots. usage: ptest.py first m T ; env PLANT, TRK"""
import sys; A=sys.argv; sys.argv=['x']; from core5 import *; sys.argv=A
f,m,T=map(int,A[1:4]); Q=other(os.environ['SRC'],f,m,T); Q=ema(Q) if HG else Q; judge(Q,['unedited '+os.environ.get('PLANT','')],torch.zeros(1,m,T//KN+6,35,device=D),[0.],[0],8); print('JOB_OK')
