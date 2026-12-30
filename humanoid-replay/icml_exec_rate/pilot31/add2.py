import re
for q in '23':
    L=open(f'q{q}.txt').read().split('\n'); s=[l for l in L if ' b2_s202' in l or 'b2_s202' in l][-1]; k=[i for i,l in enumerate(L) if 'b2_B' in l and l.strip() and not l.startswith('#')][-1]
    n=[]
    for sd in ('201','202'): n.append(s.replace('SEED=202','SEED='+sd).replace('b2_s202','b2_t'+sd).replace('b2_Hs202','b2_Hs'+sd).replace('"9 1 2"','"24 1 2"'))
    u=s.replace('SEED=202 ','').replace('b2_s202','b2_u4').replace('b2_Hs202','b2_Avar').replace('"9 1 2"','"24 1 2"').replace('up=1','up=4'); n.append(u)
    L[k:k]=n; open(f'q{q}.txt','w').write('\n'.join(L)); print('\n'.join(n))
