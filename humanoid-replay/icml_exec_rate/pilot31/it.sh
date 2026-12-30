#!/bin/sh
# middle candidate per iteration: global error, falls
for f in "$@"; do echo "== $f"; grep "(.*\[" $f | python3 -c "
import sys,re
for l in sys.stdin:
    p,r=l.split('}',1); r=re.sub(r'\[[^\]]*\]','',r).split(); print(p[:90],r[0],' '.join(x.split('(')[0].split('/')[1] if '/' in x else x for x in r[1:]),'|',' '.join(x.split('(')[1].split('/')[1] for x in r[1:] if '(' in x))
"; done
