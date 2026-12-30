import sys,glob; import torch
for d in sys.argv[1:]:
    tot=he=0; g=set(); nf=0; ex=None
    for f in sorted(glob.glob(d+'/*.pt')):
        P=torch.load(f,mmap=True,weights_only=False); te=(P[3]//100)%20==7; tot+=len(te); he+=int(te.sum()); nf+=1
        if ex is None: ex=[tuple(x.shape) for x in P],P[3][:12].tolist(),P[3].unique()[:8].tolist(),len(P[3].unique())
        g|=set((P[3]).unique().tolist())
    print(d[-12:],'files',nf,'kept windows',tot,'held out',he,'train',tot-he,'distinct ids',len(g),ex,flush=True)
