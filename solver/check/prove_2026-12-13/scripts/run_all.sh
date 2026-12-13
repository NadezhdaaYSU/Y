#!/bin/sh
# run_all.sh OUT Y CHECKER PROFILE: the literature and FPBench statements with
# both split rules, the compiler choosing the devices.
OUT="$1"; Y="$2"; CK="$3"; PR="$4"; HERE=$(dirname "$0")
games() { echo "sober: $(pgrep -x sober >/dev/null && echo running || echo none), steam: $(pgrep -x steam >/dev/null && echo running || echo none)"; }
mkdir -p "$OUT"
echo "start $(date '+%F %T') $(games)" > "$OUT/when"
for split in best widest; do
  CHECK_SECONDS=1800 python3 "$HERE/run_problems.py" "$Y" "$CK" "$PR" "$OUT" $split "$HERE"/../problems/literature/*.ysu "$HERE"/../problems/fpbench/*.ysu > "$OUT/run_$split.log" 2>&1
  echo "$split done $(date '+%F %T') $(games)" >> "$OUT/when"
done
echo "end $(date '+%F %T') $(games)" >> "$OUT/when"
