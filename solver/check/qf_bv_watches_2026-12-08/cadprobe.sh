#!/bin/bash
# CaDiCaL cut down to about what cdcl has (near.sh), on minxor016, with one more option
# changed at a time (60 s each at most). The options, one set a line, come on stdin.
#     bash cadprobe.sh CADICAL MINXOR016.cnf < OPTIONS
CAD=$1; F=$2
. "$(dirname "$0")/near.sh"
while read -r x; do
  r=$(nice -n 19 timeout 60 $CAD $F $NEAR $x 2>&1 | grep -E "^s |^c conflicts:" | awk '{printf "%s %s | ", $2, $3}')
  echo "[$x] $r"
done
