#!/bin/bash
export LC_ALL=C
# BV=... EXP=... try2.sh SEEDS CFG...: gen_sage problems (CFG: "K M P E"), base vs T conflicts, 30 s cap, CPUs 16-19
: "${BV:?set BV to the bvblast of 234ce4a}" "${EXP:?set EXP to the folder of the base and T builds}"
seeds=$1; shift
for cfg in "$@"; do set -- $cfg; for seed in $seeds; do
  f=s_${1}_${2}_${3}_${4}_$seed
  python3 -I gen_sage.py $seed $1 $2 $3 $4 $f.smt2
  $BV $f.smt2 $f.cnf $f.map > /dev/null 2>&1 || { echo "blast fail $f"; continue; }
  hdr=$(grep -m1 '^p cnf' $f.cnf | cut -d' ' -f3-); o=""
  for b in base T; do
    s=$(date +%s.%N); r=$(taskset -c 16-19 timeout 30 $EXP/$b $f.cnf /dev/null | grep -E '^c conflicts' | awk '{print $3}'); e=$(date +%s.%N)
    o="$o $b=${r:-timeout}/$(printf %.1f $(echo "$e - $s" | bc))s"
  done
  echo "$f ($hdr)$o"
done; done
