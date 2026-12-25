#!/bin/bash
# timings.sh: before and after on pdw(2;3,t), t = 19..22, one run each, one at a time, 4 jobs.
# before: before.py (F plus the cube's units as one CNF) with the old cdcl (setting 0)
# and with CaDiCaL, every proof checked by the old lrat_check; after: cnc.py with the new tools.
cd .; O=./timings; mkdir -p $O
for a in "19 348 400" "20 390 1000" "21 406 1500" "22 464 2500"; do set -- $a
  F=p$1_$2.cnf; W=/tmp/tm_$1; rm -rf $W; mkdir -p $W
  bin/cube $F $W/cubes $3 > /dev/null; sed 's/^a //' $W/cubes > $W/cubes.plain
  echo "== t=$1 n=$2 cubes=$3 $(date -u +%T)" >> $O/log.txt
  python3 bin/cnc.py $F $W/new --cubes $3 --jobs 4 --quiet >> $O/log.txt; cp $W/new/result.json $O/new_t$1.json
  YBIN=./oldbin python3 before.py $F $W/cubes.plain $W/old --solver cdcl --jobs 4 | grep '^{' > $O/old_cdcl_t$1.json
  YBIN=./oldbin python3 before.py $F $W/cubes.plain $W/cad --solver cadical --jobs 4 | grep '^{' > $O/old_cadical_t$1.json
  cat $O/old_cdcl_t$1.json $O/old_cadical_t$1.json >> $O/log.txt
done
echo "== monolithic, one core $(date -u +%T)" >> $O/log.txt
for b in "oldbin/cdcl 0" "bin/cdcl 0" "bin/cdcl 2"; do set -- $b; python3 ut.py 1 $1 p19_348.cnf /dev/null $2 | sed "s/^/$1 setting $2: /" >> $O/log.txt; done
echo "== done $(date -u +%T)" >> $O/log.txt
