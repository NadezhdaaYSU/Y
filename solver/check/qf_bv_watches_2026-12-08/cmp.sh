#!/bin/bash
# minXOR at the given widths (gen_minxor.py) through bvblast, then two cdcl builds:
# conflicts, 120 s each at most.
#     bash cmp.sh BVBLAST OLD_CDCL NEW_CDCL WIDTH...
BV=$1; OLD=$2; NEW=$3; shift 3
D=$(dirname "$0")
for w in "$@"; do
  python3 -I "$D/gen_minxor.py" $w mx$w.smt2
  $BV mx$w.smt2 mx$w.cnf mx$w.map > /dev/null 2>&1 || { echo "w=$w bvblast failed"; continue; }
  o=$(timeout 120 $OLD mx$w.cnf p.lrat | grep -E "^c conflicts" | awk '{print $3}')
  n=$(timeout 120 $NEW mx$w.cnf p.lrat | grep -E "^c conflicts" | awk '{print $3}')
  echo "w=$w vars $(head -1 mx$w.cnf | awk '{print $3, $4}') old ${o:-timeout} new ${n:-timeout}"
done
