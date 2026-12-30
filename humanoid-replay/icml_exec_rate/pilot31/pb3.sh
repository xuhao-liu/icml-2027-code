date; for q in 2 3 2b 3b 2c 3c; do echo "q$q $(grep -c end q$q.done) $(tail -1 q$q.done | cut -c1-16) $(tail -1 q$q.done | grep -o '[A-Za-z0-9_]*\.log' | head -1)"; grep -v "end 0" q$q.done | grep " end " | tail -2; done
sh d.sh $(ls -tr b3_*.log) | sed 's/  */ /g;s/chk=0,js=1,up=4,dn=.25,mn=1,kp=.5,fs=1,po=1e6,da=8,//;s/ mean.*local/ local/;s/ offset.*steps/ steps/;s/| s.clip.*//' | grep -v "last" | cut -c1-140
grep -h "global" b3_4*.log | sed 's/  */ /g;s/ pelvis.*robot/ robot/' | cut -c1-230
