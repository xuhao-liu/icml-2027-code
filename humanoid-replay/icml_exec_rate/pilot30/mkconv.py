# builds e2r.py from e2g.py with arms old:/fix:/cst: passes,omega ; run in pilot30 with rjc.py next to it
s=open('e2g.py').read(); a="from infs import inf\n"; assert s.count(a)==1; s=s.replace(a,a+"import rjc\n",1); k="    if a[:3]=='cem':\n"; assert s.count(k)==1
new='''    if a[:4] in ('org:','fix:','cst:'):
        pp,om_=a[4:].split(','); pp=int(pp); om_=float(om_); md=a[:3]; k=min(m,MB); oo=(TTC(k*W),TTC(k*W),None); f_=lambda y,p_: rjc.S[md](oo,y,p_,rp,[30e-4],REF=2,block=5,ev=False,wg=om_)[1]; f_(Q[:k],1); CNT[0]=0; t=sync()
        for s in range(0,m,k): y=Q[s:s+k]; c=len(y); y=torch.cat((y,y[:1].expand(k-c,-1,-1))); O.append(pad(f_(y,pp))[:c])
        t=sync()-t; st=CNT[0]; del oo; torch.cuda.empty_cache(); show(full,torch.cat(O),t,st); continue
'''
open('e2r.py','w').write(s.replace(k,new+k)); print('ok')
