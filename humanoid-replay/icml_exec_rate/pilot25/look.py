import json,sys,numpy as np
R=json.load(open(sys.argv[1])); fb=sys.argv[2]
z=np.load('/home/user8/borderline_run_storage/rejoin_learn_20261222/ht640.npz',allow_pickle=True); print([k for k in z.files])
used=[25,139,114,61,115,112,17,70,503,618,592,605,34,558,131,4,21,88,49,66,93,7,65,52,14,122,517,475,577,135,51,8,78,57,574,2,158,504,100,140,90,28,136,24,82,119,94,105]
ks=[k for k in R if k.endswith(fb)]; print(ks)
for i in range(len(used)): print(i,used[i],' '.join('%7.2f/%5.2f/%3.0f%%'%(R[k]['glob'][i],R[k]['loc'][i],100*R[k]['fall'][i]) for k in ks))
