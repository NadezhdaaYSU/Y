#!/bin/bash
# Bare CaDiCaL (no inprocessing, clause deletion, reason bumping, chronological backtracking,
# on-the-fly strengthening, shrinking or lucky phases) on cad_P1.cnf and cad_P3.cnf, each mode alone.
#     bash cadbare.sh CADICAL
CAD=$1
for f in cad_P1 cad_P3; do
  for x in "--stabilizeonly=true" "--stabilize=false"; do
    r=$(nice -n 19 timeout 60 $CAD $f.cnf --inprocessing=false --bumpreason=false --reduce=false --chrono=0 --otfs=false --shrink=0 --lucky=false $x 2>&1 | grep -E "^s |^c conflicts:" | awk '{printf "%s %s | ", $2, $3}')
    echo "$f cadical bare $x: $r"
  done
done
