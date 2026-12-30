cd /data/private/user8/opensource/icml_exec_rate/pilot31
for t in "" h; do
 for c in "7:6 1 1:1:1" "20:9 1 2:2:2" "50:24 1 2:2:2"; do n=$(echo "$c"|cut -d: -f1); s=$(echo "$c"|cut -d: -f2); w=$(echo "$c"|cut -d: -f3); m=$(echo "$c"|cut -d: -f4)
  TRK=$t NW=$w WT=1 M0=$m sh fh5.sh $1 tm9_$n$t "$s"
 done
done
