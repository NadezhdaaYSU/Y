#!/bin/sh
# cdcl builds on minxor016 until they answer, 600 s at most, at once, each under a 4 GB scope.
#     sh run600.sh MINXOR016.cnf NAME:CDCL ...     (writes NAME.out)
F=$1; shift
cap() { systemd-run --user --scope -q -p MemoryMax=4G -p MemorySwapMax=0 -p OOMPolicy=continue nice -n 19 "$@"; }
for b in "$@"; do
  n=${b%%:*}; p=${b#*:}
  ( s=$(date +%s.%N); cap timeout 600 $p $F $n.lrat > $n.out 2>&1; echo "exit $? secs $(echo "$(date +%s.%N) - $s" | bc)" >> $n.out; rm -f $n.lrat ) &
done
wait
