for i in $(seq 1 115); do a=$(grep -c global icG.log); b=$(grep -c global icGh.log); [ $a -ge 6 ] && [ $b -ge 5 ] && break; sleep 5; done; date; echo $a $b
