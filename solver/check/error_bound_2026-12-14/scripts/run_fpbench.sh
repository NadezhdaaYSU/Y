#!/bin/sh
# run_fpbench.sh FPTAYLOR GAPPA: in the current folder (which holds Y and a
# pinned .ysu_hw_profile), one step at a time: FPTaylor's bounds, Y's least
# bounds with its default options and with --prove-threads=1, then Gappa's
# own bounds from the scripts Y writes. Writes `when` with the time and
# whether Sober or Steam ran at each step.
fpt="$1"; gappa="$2"; here=$(cd "$(dirname "$0")" && pwd); fpb="$here/../fpb"
games() { echo "sober: $(pgrep -x sober >/dev/null && echo running || echo none), steam: $(pgrep -x steam >/dev/null && echo running || echo none)"; }
step() { echo "$1 $(date '+%F %T') $(games)" >> when; }
step start
python3 "$here/fptaylor_run.py" "$fpt" "$fpb" fptaylor.csv > fptaylor.log 2>&1; step fptaylor_done
python3 "$here/y_tightest.py" ./Y "$fpb" y_default.csv > y_default.log 2>&1; step y_default_done
Y_EB_OPTIONS=--prove-threads=1 python3 "$here/y_tightest.py" ./Y "$fpb" y_threads1.csv > y_threads1.log 2>&1; step y_threads1_done
python3 "$here/gappa_bound.py" ./Y "$gappa" "$fpb" y_default.csv gappa.csv > gappa.log 2>&1; step gappa_done
