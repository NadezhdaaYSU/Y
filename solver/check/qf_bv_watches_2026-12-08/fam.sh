#!/bin/bash
# Problems 1..N of the minXOR family (gen_family.py) through bvblast, then two cdcl builds:
# conflicts, 120 s each at most.
#     bash fam.sh BVBLAST OLD_CDCL NEW_CDCL N
BV=$1; OLD=$2; NEW=$3
D=$(dirname "$0")
for s in $(seq 1 ${4:-16}); do
  python3 -I "$D/gen_family.py" $s f$s.smt2
  $BV f$s.smt2 f$s.cnf > /dev/null 2>&1 || { echo "s=$s bvblast failed"; continue; }
  o=$(timeout 120 $OLD f$s.cnf p.lrat | grep -E "^c conflicts" | awk "{print \$3}")
  n=$(timeout 120 $NEW f$s.cnf p.lrat | grep -E "^c conflicts" | awk "{print \$3}")
  echo "s=$s w=$((9 + s % 3)) old ${o:-timeout} new ${n:-timeout}"
done
