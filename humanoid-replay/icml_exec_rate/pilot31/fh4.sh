cd /data/private/user8/opensource/icml_exec_rate/pilot31
sed 's/chk=0/chk=8/g' fh.sh > fhc.sh
NW=12 WT=1 sh fhc.sh 2 fh2c "8 3 4"
TRK=h NW=12 WT=1 sh fhc.sh 2 fh2ch "8 3 4"
