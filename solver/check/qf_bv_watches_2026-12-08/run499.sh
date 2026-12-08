#!/bin/sh
# The solver of this record on the 499 problems of ../qf_bv_ties_2026-12-07/ under the race's
# limits (60 s, 6 GB, 4 at a time), with that record's solve.py, after waiting for no game.
#     sh run499.sh SOLVER_DIR Z3 BENCH_ROOT     (SOLVER_DIR holds bvblast, cdcl and lrat_check)
D=$(cd "$(dirname "$0")" && pwd); T=$D/../qf_bv_ties_2026-12-07
mkdir -p cnf_unused
while pgrep -x sober >/dev/null || pgrep -x steam >/dev/null; do echo "game running $(date '+%F %T'), waiting" >> run499.log; sleep 60; done
echo "start fifo $(date '+%F %T') (sober and steam not running)" >> run499.log
python3 -I "$T/solve.py" "$1" - "$2" "$3" "$T/list499.txt" "$D/../qf_bv_2026_fair_2026-12-04/race_60s.csv" m499_fifo.csv cnf_unused 60 4 6G >> run499.log 2>&1
echo "end fifo $(date '+%F %T')" >> run499.log
