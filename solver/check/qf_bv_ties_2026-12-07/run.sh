#!/bin/sh
# Both builds on the 499 files, one after the other, under the race's limits; no CaDiCaL.
#   sh run.sh WORK Z3 LIBDIR RACE_CSV
# WORK holds ours_tie/ and ours_ca0bd80/ (bvblast, cdcl and lrat_check built from this commit and
# from ca0bd80) and gets m499_tie.csv, m499_ca0bd80.csv and run.log; LIBDIR is the SMT-LIB tree
# that list499.txt's paths are relative to; RACE_CSV is ../qf_bv_2026_fair_2026-12-04/race_60s.csv.
# As run, with the local paths made arguments.
HERE=$(cd "$(dirname "$0")" && pwd)
WORK=$1; Z3=$2; LIB=$3; R=$4
cd "$WORK" || exit 1
mkdir -p cnf_unused
for b in tie ca0bd80; do
  while pgrep -x sober >/dev/null || pgrep -x steam >/dev/null; do echo "game running $(date '+%F %T'), waiting" >> run.log; sleep 60; done
  echo "start $b $(date '+%F %T') (sober and steam not running)" >> run.log
  python3 -I "$HERE/solve.py" "$WORK/ours_$b" - "$Z3" "$LIB" "$HERE/list499.txt" "$R" m499_$b.csv cnf_unused 60 4 6G >> run.log 2>&1
  echo "end $b $(date '+%F %T')" >> run.log
done
