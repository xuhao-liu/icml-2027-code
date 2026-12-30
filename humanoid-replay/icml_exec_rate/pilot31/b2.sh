date; tail -qn1 q2.done q3.done | cut -c1-120
for f in $(ls -tr b2_*.log); do grep -E " geo |geometric|Error" $f | sed "s/^/$f /; s/mb=1,irl=1,wg=3,r=.5,upd=3,lam=.003,cj=1,up=1//; s/ offset cm.*replay//; s/pelvis offset.*robot-steps/steps/" | cut -c1-190; done
