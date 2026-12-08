#!/bin/bash
# Bare CaDiCaL (as cadbare.sh), stable mode only, on cad_P1.cnf, one more option changed at a
# time (60 s each at most). The options, one set a line, come on stdin.
#     bash cadstable.sh CADICAL < OPTIONS
CAD=$1
B="--inprocessing=false --bumpreason=false --reduce=false --chrono=0 --otfs=false --shrink=0 --lucky=false --stabilizeonly=true"
while read -r x; do
  r=$(nice -n 19 timeout 60 $CAD cad_P1.cnf $B $x 2>&1 | grep -E "^s |^c conflicts:" | awk '{printf "%s %s | ", $2, $3}')
  echo "[$x] $r"
done
