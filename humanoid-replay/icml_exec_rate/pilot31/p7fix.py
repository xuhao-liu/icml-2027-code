t=open('mk7.py').read()
a="sim0=sim; sim7=patch_sim(); globals()['sim']=sim7\n"; assert t.count(a)==1
b=a.replace("globals()['sim']=sim7","globals()['sim']=sim7; inspect.unwrap(Editor.sims).__globals__['sim']=sim7")+'''REP=[]
def patch_judge():
    jg=inspect.unwrap(judge).__globals__; f0=jg['replay']; src=inspect.getsource(f0); a="    f=lambda x:x.view(m,R).mean(1).cpu().numpy()"; assert src.count(a)==1
    gb=inspect.unwrap(f0).__globals__; gb['REP']=REP; exec(compile(src.replace(a,"    REP.append((100*gl/c).view(m,R).cpu().numpy())\\n"+a),'replay7','exec'),gb); jg['replay']=gb['replay']
patch_judge(); judge0=judge
def judge(Q,nms,*a,**k):
    O=judge0(Q,nms,*a,**k); r=REP[-1].reshape(len(nms),len(Q),-1)
    for i,x in enumerate(nms): O[x]['rep']=[[round(float(v),2) for v in y] for y in r[i]]; O[x]['spr']=(r[i].max(1)-r[i].min(1)).tolist()
    return O
'''
t=t.replace(a,b); open('mk7.py','w').write(t)
