#!/bin/sh
# sweep.sh SRC OLD_Y NEW_Y OUT: compiles every .ysu file tracked at the commit
# that SRC was extracted from (a copy, so that certificates written beside a
# program never land in the repository) with both compilers, four ways each
# (sweep_one.sh), 16 programs at a time, then counts the results per way.
src="$1"; old="$2"; new="$3"; out="$4"; here=$(cd "$(dirname "$0")" && pwd)
mkdir -p "$out/csv"
games() { echo "sober: $(pgrep -x sober >/dev/null && echo running || echo none), steam: $(pgrep -x steam >/dev/null && echo running || echo none)"; }
echo "start $(date '+%F %T') $(games)" > "$out/when"
xargs -P 16 -I{} sh "$here/sweep_one.sh" "$src" "$old" "$new" "$out/csv" {} < "$out/programs.txt"
echo "end $(date '+%F %T') $(games)" >> "$out/when"
cat "$out"/csv/*.csv | sort > "$out/results.csv"
for i in 2 3 4 5; do
  case $i in 2) w=guarantees ;; 3) w=llvm ;; 4) w=llvm_g ;; 5) w=ptx ;; esac
  printf '%s: ' "$w"; cut -d, -f$i "$out/results.csv" | sort | uniq -c | tr '\n' ' '; echo
done > "$out/counts.txt"
cat "$out/counts.txt"
