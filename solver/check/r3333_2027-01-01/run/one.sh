#!/bin/bash
# one.sh family id : solve one case (small formula: Y's own solver cdcl; if it has a model or takes too long: CaDiCaL on the 59-vertex formula),
# trim the proof, check it with Y's lrat_check and with the Rocq-extracted checker
F=$1; id=$2; T=${3:-40}; D=/dev/shm/run/$BASHPID; mkdir -p $D; ulimit -s unlimited; export OCAMLRUNPARAM="s=8M,o=200"
now(){ date +%s.%N; }
gen(){ ./rq16 gen $F.txt $id $1 > $2/f.cnf; }
s=$(now); gen core $D; timeout $T ./y_cdcl $D/f.cnf $D/f.lrat 2 > /dev/null; rc=$?; ts=$(echo "$(now)-$s"|bc); by=Y; tier=core; W=$D; r0=$rc
if [ $rc != 20 ]; then W=$PWD/tmp/$BASHPID; mkdir -p $W; k=$(awk -v i=$id '$1==i{print substr($6,1,1); exit}' $F.txt); if [ $F = f1 ]; then tier=$((11-k)),10,5; else tier=10,13,0; fi; s=$(now); gen $tier $W; cadical -q -n -t 20000 --lrat --no-binary $W/f.cnf $W/f.lrat > /dev/null; rc=$?; ts=$(echo "$(now)-$s"|bc); by=cadical; fi
if [ $rc = 20 ]; then
 nc=$(head -1 $W/f.cnf | cut -d' ' -f4); st=$(./trim2 $W/f.lrat $nc $W/t.lrat $W/t.bin 2>&1 | tr ' ' '_'); rm $W/f.lrat
 y=$(./y_lrat_check $W/f.cnf $W/t.lrat | tail -1 | tr ' ' '_'); s=$(now); c=$(./rq16 check $F.txt $id $tier $W/t.bin | tail -1 | tr ' ' '_'); tc=$(echo "$(now)-$s"|bc)
 h=$(sha256sum $W/t.lrat | cut -c1-64); hf=$(sha256sum $W/f.cnf | cut -c1-64); sz=$(stat -c %s $W/t.lrat)
 echo "$id $tier UNSAT by=$by core_rc=$r0 solve=$ts Y=$y Rocq16=$c check=$tc bytes=$sz $st cnf=$hf proof=$h"
 if [ $((id % 500)) = 7 ]; then xz -T1 -1 -c $W/t.lrat > keep/$F.$id.$tier.lrat.xz; fi
else echo "$id $tier rc=$rc core_rc=$r0 solve=$ts"; fi
rm -r $D; [ $W != $D ] && rm -r $W; exit 0
