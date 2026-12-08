#!/bin/bash
# As cadprobe.sh, in stable mode only, 30 s each at most, printing what elimination,
# factoring and probing did.
#     bash stprobe.sh CADICAL MINXOR016.cnf < OPTIONS
CAD=$1; F=$2
. "$(dirname "$0")/near.sh"
while read -r x; do
  r=$(nice -n 19 timeout 30 $CAD $F $NEAR --stabilizeonly=true $x 2>&1 | grep -E "^s |^c conflicts:|^c eliminated:|^c factored:|^c probed:|^c failed:" | awk '{printf "%s %s | ", $2, $3}')
  echo "[$x] $r"
done
