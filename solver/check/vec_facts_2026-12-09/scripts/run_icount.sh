#!/bin/bash
# instructions and cycles (user space) of each build on each CNF; 3 rounds, builds interleaved
IC=${ICOUNT:-./icount}
CNF=${CNF_DIR:-./cnf}
out=$1; shift
echo "round,build,file,instructions,cycles,exit" > $out
for r in 1 2 3; do
 for f in Sage2__bench_3470.smt2.cnf mcm__03.smt2.cnf bruttomesso__lfsr__lfsr_004_127_048.smt2.cnf pspace__shift1add.19970.smt2.cnf float__div.c.50.smt2.cnf; do
  for b in "$@"; do
   name=$(basename $(dirname $b))_$(basename $b)
   line=$(systemd-run --user --scope -q -p MemoryMax=6G -p MemorySwapMax=0 -p OOMPolicy=continue taskset -c 2 nice -n 10 $IC $b $CNF/$f /dev/null 2>&1 | grep "^icount")
   set -- "$@"
   echo "$r,$name,$f,$(echo $line | awk '{print $3","$5","$7}')" >> $out
  done
 done
done
