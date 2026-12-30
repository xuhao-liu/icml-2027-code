grep -E " geo |Error" "$@" 2>/dev/null| cut -c1-230 | sed 's/mb=1,irl=1,wg=3,upd=3,cj=1,//; s/ offset cm.*replay//;s/steps  *//;s/s.clip.*//'
