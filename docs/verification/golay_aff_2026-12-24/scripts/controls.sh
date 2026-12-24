#!/bin/bash
# Can compare.py fail? Each control changes one thing in a copy of raw/ and
# compare.py must report it and exit 1. From the repository root:
#   bash docs/verification/golay_aff_2026-12-24/scripts/controls.sh
set -u
R=docs/verification/golay_aff_2026-12-24
E1=docs/verification/golay_rebuild_2026-12-23/raw
E2=docs/verification/golay_gpu_2026-12-24/raw
fails=0
control() {  # control <file> <sed program> <what>
  local t; t=$(mktemp -d)
  cp -r "$R/raw/." "$t/"
  rm -rf "$t/suites"
  sed -i "$2" "$t/$1"
  echo "== control: $3 (in $1, sed '$2')"
  python3 "$R/scripts/compare.py" "$t" "$E1" "$E2" | grep -E "^PROBLEM|lengths,"
  local rc=${PIPESTATUS[0]}
  echo "exit $rc"
  [ "$rc" = 1 ] || { echo "CONTROL NOT CAUGHT"; fails=$((fails + 1)); }
  rm -rf "$t"
}
control aff_elim_gpu.txt '/## round 2 aff/,$ s/ee50287300005a00/ee50287300005a01/' \
  "the affine search's sum at 64 changed in its second GPU round"
control aff_elim_cpu.txt '/## round 1 aff/,/## round 1 elim/ s/^  52       512/  52       520/' \
  "a count at 52 changed"
control aff_elim_cpu.txt '/## round 2 aff/,$d' \
  "the last CPU round of the affine search taken away"
control aff_gpu_72_76.txt 's/^# exit 0/# exit 1/' \
  "a run that did not exit 0"
control aff_gpu_82_first.txt '/^all as known/d' \
  "the first run at 82 without its last line"
control aff_gpu_72_76.txt '/^  74 /d' \
  "a length taken out of a run"
control aff_gpu_64_parts.txt '0,/ part 300000:700000/ s/ part 300000:700000 count \([0-9]*\) packed \(.\{15\}\)./ part 300000:700000 count \1 packed \2f/' \
  "the sum of a part changed"
control aff_gpu_64_parts.txt '/ part 300000:700000/d' \
  "a part taken away"
control sample100.txt '/^extra chunk 0x55555/d' \
  "an extra chunk at 100 that did not finish"
control sample100.txt '0,/^chunk [0-9]* aff/ {/^chunk [0-9]* aff/d}' \
  "a drawn chunk at 100 taken away"
echo "controls not caught: $fails"
[ "$fails" = 0 ]
