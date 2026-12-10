#!/bin/sh
# The portfolio "0 raw 1" (helpers 1,400,000 KB of address space each, CNFs over 100,000,000 bytes
# alone) on the 499 files of the ties record and the 147 the full run missed (513 in all), under the
# race's limits (60 s, 6 GB, 4 at a time on 4 physical cores each). Run in the work folder, holding
# solve_port.py, list513.txt and ours_port/ (bvblast, cdcl, lrat_check, portfolio_measured.sh as
# portfolio.sh); Y_CHECK is the repository's solver/check, Z3 the z3 to check models with, SMTLIB
# the unpacked QF_BV library.
: "${Y_CHECK:?}" "${Z3:?}" "${SMTLIB:?}"
mkdir -p tmp513_3
while pgrep -x sober >/dev/null || pgrep -x steam >/dev/null; do echo "game running $(date '+%F %T'), waiting" >> run513_3.log; sleep 60; done
echo "start $(date '+%F %T') (sober and steam not running)" >> run513_3.log
NTFH_HELPER_KB=1400000 NTFH_SOLO_BYTES=100000000 python3 -I solve_port.py ours_port "0 raw 1" "$Z3" "$SMTLIB" list513.txt "$Y_CHECK/qf_bv_2026_fair_2026-12-04/race_60s.csv" port513_3.csv tmp513_3 60 4 6G >> run513_3.log 2>&1
echo "end $(date '+%F %T')" >> run513_3.log
