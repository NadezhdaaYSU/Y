#!/bin/bash
# Can compare.py fail? Each control changes one thing in a copy of raw/ and
# compare.py must report it and exit 1. From the repository root:
#   bash docs/verification/golay_gpu_2026-12-24/scripts/controls.sh
set -u
R=docs/verification/golay_gpu_2026-12-24
E=docs/verification/golay_rebuild_2026-12-23/raw
fails=0
control() {  # control <file> <sed program> <what>
  local t; t=$(mktemp -d)
  cp -r "$R/raw/." "$t/"
  rm -rf "$t/suites"
  sed -i "$2" "$t/$1"
  echo "== control: $3 (in $1, sed '$2')"
  python3 "$R/scripts/compare.py" "$t" "$E" | grep -E "^PROBLEM|lengths,"
  local rc=${PIPESTATUS[0]}
  echo "exit $rc"
  [ "$rc" = 1 ] || { echo "CONTROL NOT CAUGHT"; fails=$((fails + 1)); }
  rm -rf "$t"
}
control elim_cpu_gpu.txt '/## round 1 gpu/,/## round 2/ s/ee50287300005a00/ee50287300005a01/' \
  "a GPU sum at 64 changed in one round"
control elim_cpu_80.txt 's/^  80    102912/  80    102920/' \
  "the count at 80 changed"
control hv_gpu_ab.txt '/## round 3 variant B/,$d' \
  "the last round of the quad walk taken away"
control elim_gpu_74.txt 's/^# exit 0/# exit 1/' \
  "a run that did not exit 0"
control elim_gpu_4_46.txt 's/dbb404e6000004c0/dbb404e6000004c1/' \
  "the sum at 40 changed, so it differs from the other runs and the earlier record"
control elim_gpu_66_70.txt '/^  68 /d' \
  "a length taken out of a run"
echo "controls not caught: $fails"
[ "$fails" = 0 ]
