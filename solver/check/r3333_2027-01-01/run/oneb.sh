#!/bin/bash
# oneb.sh id : one balanced case: formula from Rocq, LRAT proof from CaDiCaL, trimmed, checked by Y's checker and by the Rocq-extracted checker
id=$1; W=$PWD/tmp/b$BASHPID; mkdir -p $W; ulimit -s unlimited; export OCAMLRUNPARAM="s=8M,o=200"
now(){ date +%s.%N; }
s=$(now); ./rqb gen b.txt $id > $W/f.cnf; cadical -q -n --lrat --no-binary $W/f.cnf $W/f.lrat > /dev/null; rc=$?; ts=$(echo "$(now)-$s"|bc)
if [ $rc = 20 ]; then
 nc=$(head -1 $W/f.cnf | cut -d' ' -f4); raw=$(stat -c %s $W/f.lrat); st=$(./trim2 $W/f.lrat $nc $W/t.lrat $W/t.bin 2>&1 | tr ' ' '_'); rm $W/f.lrat
 y=$(./y_lrat_check $W/f.cnf $W/t.lrat | tail -1 | tr ' ' '_'); s=$(now); c=$(./rqb check b.txt $id $W/t.bin | tail -1 | tr ' ' '_'); tc=$(echo "$(now)-$s"|bc)
 echo "$id UNSAT solve=$ts Y=$y Rocq16=$c check=$tc raw=$raw bytes=$(stat -c %s $W/t.lrat) $st cnf=$(sha256sum $W/f.cnf | cut -c1-64) proof=$(sha256sum $W/t.lrat | cut -c1-64)"
 [ $((id % 26)) = 7 ] && xz -T1 -1 -c $W/t.lrat > keep/b.$id.lrat.xz
else echo "$id rc=$rc solve=$ts"; fi
rm -r $W; exit 0
