import json,sys
R=json.load(open(sys.argv[1])); ks=[k for k in R if not sys.argv[2:] or any(q in k for q in sys.argv[2:])]
for k in ks:
    v=R[k]; print(f'{k[:60]}\n g',' '.join(f'{x:5.1f}' for x in v['glob']),'\n f',' '.join(f'{100*x:5.0f}' for x in v['fall']),'\n b',' '.join(f'{max(x,0)**.5:5.1f}' for x in v['bias']),'\n r',' '.join(f'{max(x,0)**.5:5.1f}' for x in v['var']))
