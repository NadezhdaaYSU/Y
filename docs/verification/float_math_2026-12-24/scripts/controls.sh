#!/bin/bash
# Can compare.py fail? Each control changes one thing in a copy of raw/, and
# compare.py must report it and exit 1. From the repository root:
#   bash docs/verification/float_math_2026-12-24/scripts/controls.sh
set -u
R=docs/verification/float_math_2026-12-24
fails=0
control() { # control FILE SED-PROGRAM WHAT
  local t; t=$(mktemp -d)
  cp "$R"/raw/*.txt "$t/"
  sed -i "$2" "$t/$1"
  echo "== control: $3 (in $1, sed '$2')"
  if cmp -s "$R/raw/$1" "$t/$1"; then echo "THE CONTROL CHANGED NOTHING"; fails=$((fails + 1)); fi
  python3 "$R/scripts/compare.py" "$t" | grep -E "^PROBLEM|problems$"
  local rc=${PIPESTATUS[0]}
  echo "exit $rc"
  [ "$rc" = 1 ] || { echo "CONTROL NOT CAUGHT"; fails=$((fails + 1)); }
  rm -rf "$t"
}
control f64.txt '/^cos seed 3/ s/ 0 wrong/ 1 wrong/' "one wrong F64 result"
control f64_slow_path.txt '/^pow seed 2/d' "a process of the slow path taken away"
control f32_all.txt '/^log slice 7:/ s/sum [0-9a-f]/sum f/' "a digit of one F32 sum changed"
control f32_all.txt '/^sqrt slice 0:/ s/: [0-9]* checked/: 143165575 checked/' "one F32 argument fewer"
control f32_pow.txt '$ i # a command failed' "a process that failed"
control rate.txt '/^given/ s/52 of them/51 of them/' "one hard argument that the fast path rounds right"
control rate.txt '/^sin seed 1/ s/ 0 wrong with it/ 1 wrong with it/' "one result wrong after the slow path"
control gpu_bits.txt '/^exp: all/ s/.$/0/; /^exp: all/ s/f0$/f1/' "the last digit of one GPU sum changed"
control gpu_bits.txt '/^fma:/ s/, 0 differ from MPFR/, 1 differ from MPFR/' "one fma that MPFR rounds differently"
control gpu_bits.txt '/^text of F32/d' "one kind of text missing from the GPU"
control text64.txt '/^text 64 [0-9]* 9:/ s/longest text 327/longest text 326/' "a run that never printed the longest text"
control text32.txt '/^text 32 0 16777216/d' "a slice of the F32 texts taken away"
control speed_gpu.txt '/^sqrtf/ s/the same sum/other bits/' "two square roots with different sums"
control speed_cpu.txt '/^powf/d' "a function missing from the CPU times"
control shape.txt '/^k_pow / s/ 0 bytes of spills/ 8 bytes of spills/' "a kernel with spills"
echo "controls not caught: $fails"
[ "$fails" = 0 ]
