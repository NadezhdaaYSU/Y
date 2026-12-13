#!/bin/sh
# final_runs.sh OUT Y: the runs of the record, one after the other: every
# problem with both split rules (run_all.sh), then the device comparison
# (devices.py, 5 rounds). Y is the compiler; run from the repository root.
OUT="$1"; Y="$2"; HERE=$(dirname "$0")
sh "$HERE/run_all.sh" "$OUT/problems" "$Y" tools/ycert_check.py "$HERE/profile"
games() { echo "sober: $(pgrep -x sober >/dev/null && echo running || echo none), steam: $(pgrep -x steam >/dev/null && echo running || echo none)"; }
echo "devices start $(date '+%F %T') $(games)" > "$OUT/devices_when"
python3 "$HERE/devices.py" "$Y" "$HERE/profile" "$OUT/devices" 5 > "$OUT/devices_log.txt" 2>&1
echo "devices end $(date '+%F %T') $(games)" >> "$OUT/devices_when"
