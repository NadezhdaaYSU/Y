#!/bin/bash
# run.sh BEFORE AFTER BIN OUT: the timings of README.md. BEFORE and AFTER: checkouts without and with this change (BEFORE
# needs python-sat); BIN: the folder of cdcl, lrat_check, rado_search and shrink.
export TIMEFORMAT='%R s real %U user %S sys' PYTHONDONTWRITEBYTECODE=1
mkdir -p "$4/before" "$4/after"
one() { n=$1; w=$2; src=$3; shift 3
  ( time python3 "$src/tools/discover/discover.py" "$@" --bin "$BIN" --out "$OUT/$w/$n" > "$OUT/$w/$n.out" 2>&1 ) 2> "$OUT/$w/$n.time"
  echo "$w $n $(cat "$OUT/$w/$n.time")" >> "$OUT/timings.txt"; }
B=$1; A=$2; BIN=$3; OUT=$4
for x in "before $B" "after $A"; do set -- $x
  one a1b1r3 "$1" "$2" 1 1 3 --k 2 7 --cmax 5 --M 6 --no-allk
  one a1b3r2 "$1" "$2" 1 3 2 --k 3 16 --cmax 20 --M 6 --no-allk
  one a1b2r3 "$1" "$2" 1 2 3 --k 4 16 --cmax 8 --M 12 --no-allk
  one full_a1b1r3 "$1" "$2" 1 1 3 --k 2 7 --cmax 5 --M 6
  one full_a1b2r3 "$1" "$2" 1 2 3 --k 4 16 --cmax 8 --M 12
done
