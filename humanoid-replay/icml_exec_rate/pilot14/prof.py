import sys; sys.argv=['cbake.py','time']; from cbake import *
torch.set_num_threads(8); o=CTTC(8); e=o.e; C.bake(o,fresh(0,1,1000).cpu()[:,:60],torch.zeros(1,14,35),.5); x=e.base()
print({k:tuple(v.shape) for k,v in e.net.w.items()})
from torch.profiler import profile,ProfilerActivity
with torch.no_grad():
    for _ in range(20): e.net(x,e.C)
    with profile(activities=[ProfilerActivity.CPU]) as p:
        for _ in range(100): e.net(x,e.C)
print(p.key_averages().table(sort_by='self_cpu_time_total',row_limit=12,max_name_column_width=30))
