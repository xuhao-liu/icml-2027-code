"""Part B: same sequential depth and same number of segments, cuts at equal spacing against cuts placed by the contact schedule"""
import sys
sys.argv,ARGS=[sys.argv[0]],sys.argv[1:]
exec(open('/data/private/user8/opensource/icml_exec_rate/pilot3/partA.py').read().split("if __name__=='__main__':")[0])
DEPTH=300; K=8; G0=10; COST=np.array([2.88,2.38,.88,.43,.24])  # leftover energy by both-feet re-plants, from Part A (HoloMotion v2.0, 2-4 s row; last value 4-6 s row)
def plan(both):
    """cuts b_0=0<b_1<...<b_K=T; segment k covers [b_k,b_k+1) and starts at b_k+1-DEPTH. Minimise sum over segments of length*COST(re-plants during burn-in)"""
    m=T//G0; INF=1e18; best=np.full((K+1,m+1),INF); arg=np.zeros((K+1,m+1),int); best[0,0]=0.
    for k in range(K):
        for a in range(m):
            if best[k,a]>=INF: continue
            for b in range(a+1,min(m,a+DEPTH//G0)+1):
                if k==0: w=0.
                else: s=max(0,b*G0-DEPTH); w=0. if s==0 else (b-a)*COST[min(int((both[a*G0]-both[s]).min()),4)]
                if best[k,a]+w<best[k+1,b]: best[k+1,b]=best[k,a]+w; arg[k+1,b]=a
    b=[m]
    for k in range(K,0,-1): b.append(arg[k,b[-1]])
    return [x*G0 for x in b[::-1]]
def job(i):
    if getattr(trk,'G',None) is None: trk.G=dict(v2=V2,sonic=Sonic)[ARGS[0]]()
    tr,_=c.get(i); tr=dict(tr); ref=tr['ref']
    if len(ref)<T+70: return None
    both=np.cumsum(touch(ref),0)
    try:
        S=[run(tr,0,T,1e-6,100*r+1) for r in range(REP)]
        if any(fell(s,ref[:T]) for s in S): return dict(i=i,fell=1)
        P=[pts(s) for s in S]; ms=lambda a,b:((a-b)**2).sum(-1).mean(-1); fl=np.mean([ms(P[a],P[b]) for a,b in ((0,1),(2,3),(0,2),(1,3))],0); R=dict(i=i,floor=float(fl[200:].mean()),planted=int(both[T-1].min()))
        for nm,b in (('fixed',[0]+[DEPTH+k*(T-DEPTH)//(K-1) for k in range(K)]),('contact',plan(both[:T]))):
            o=np.empty((T,36)); fe=0; sm=[]
            for k in range(K):
                s=max(0,b[k+1]-DEPTH); q=run(tr,s,b[k+1]-s,1e-6,7+k); fe|=fell(q,ref[s:b[k+1]]); o[b[k]:b[k+1]]=q[b[k]-s:]
            p=pts(o); R[nm]=float((np.mean([ms(p,x) for x in P],0)-fl)[200:].mean()); R[nm+'_fell']=int(fe); R[nm+'_cuts']=[int(v) for v in b]; R[nm+'_n']=[int((both[b[k]]-both[max(0,b[k+1]-DEPTH)]).min()) for k in range(1,K)]
    except Exception as ex: return dict(i=i,error=repr(ex)[:200])
    return R
if __name__=='__main__':
    c.initialize(); trk.G=None; name,num,np_=ARGS[0],int(ARGS[1]),int(ARGS[2]); z=np.load('/home/user8/borderline_run_storage/rejoin_learn_20261222/ht640.npz'); used=set(int(i) for i in z['idx'])|{json.loads(l)['i'] for l in open(OUT/'A_v2.jsonl')}; ids=[i for i in range(len(c.entries)) if i not in used]; ids.sort(key=lambda i:hashlib.sha256(f'cuts{i}'.encode()).hexdigest()); R=[]; f=open(OUT/f'B_{name}.jsonl','w')
    with mp.get_context('fork').Pool(np_,maxtasksperchild=8) as pool:
        for r in pool.imap_unordered(job,ids):
            if r is None: continue
            R.append(r); f.write(json.dumps(r)+'\n'); f.flush()
            if len(R)>=num: pool.terminate(); break
    g=[r for r in R if 'fixed' in r]; a,b,fl=[np.array([r[k] for r in g]) for k in('fixed','contact','floor')]; rng=np.random.default_rng(0); B=[(lambda j:1-b[j].mean()/a[j].mean())(rng.integers(0,len(g),len(g))) for _ in range(2000)]
    print(f'{name}: clips {len(R)} used {len(g)} errors {sum("error" in r for r in R)} depth {DEPTH} of {T} frames, {K} segments'); print('extra energy 1e-4 m^2: fixed',(1e4*a.mean()).round(3),'contact',(1e4*b.mean()).round(3),'floor',(1e4*fl.mean()).round(3),'| medians',(1e4*np.median(a)).round(3),(1e4*np.median(b)).round(3),(1e4*np.median(fl)).round(3)); print(f'reduction {100*(1-b.mean()/a.mean()):.0f}% [{100*np.percentile(B,2.5):.0f},{100*np.percentile(B,97.5):.0f}]  RULE >= 30% and interval above 0'); print('excess ratio to floor (rms) fixed',round(float((1+a.mean()/fl.mean())**.5),3),'contact',round(float((1+b.mean()/fl.mean())**.5),3)); print('re-plants in burn-in, mean: fixed',np.mean([np.minimum(r['fixed_n'],4).mean() for r in g]).round(2),'contact',np.mean([np.minimum(r['contact_n'],4).mean() for r in g]).round(2),'falls',sum(r['fixed_fell'] for r in g),sum(r['contact_fell'] for r in g)); print('JOB_OK')