#!/bin/bash
# BV=... EXP=... try.sh SEEDS CFG...: planted problems, base vs T conflicts (20 s cap each), on CPUs 16-19
: "${BV:?set BV to the bvblast of 234ce4a}" "${EXP:?set EXP to the folder of the base and T builds}"
seeds=$1; shift
for cfg in "$@"; do set -- $cfg; for seed in $seeds; do
  f=p_${1}_${2}_${3}_${4}_$seed
  python3 -I gen_planted.py $seed $1 $2 $3 $4 $f.smt2
  $BV $f.smt2 $f.cnf $f.map > /dev/null 2>&1 || { echo "blast fail $f"; continue; }
  hdr=$(grep -m1 '^p cnf' $f.cnf | cut -d' ' -f3-); o=""
  for b in base T; do
    r=$(taskset -c 16-19 timeout 20 $EXP/$b $f.cnf /dev/null | grep -E '^c conflicts' | awk '{print $3}')
    o="$o $b=${r:-timeout}"
  done
  echo "$f ($hdr)$o"
done; done
