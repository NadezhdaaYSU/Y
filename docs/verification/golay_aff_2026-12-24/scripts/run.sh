#!/bin/bash
# Every command of this record, from the repository root, with the release
# compiler built from this commit's sources (cargo build --release) and the
# repository's .ysu_hw_profile. The whole script ran under
#   systemd-run --user --scope -q -p MemoryMax=8G -p MemorySwapMax=0
# with TMPDIR pointed at a scratch folder.
set -u
R=docs/verification/golay_aff_2026-12-24
OUT=${OUT:-$R/raw}
G=tools/golay/run_golay.py
E1=docs/verification/golay_rebuild_2026-12-23/raw
E2=docs/verification/golay_gpu_2026-12-24/raw
export Y_BIN="$PWD/target/release/Y" Y_GOLAY_PROFILE="$PWD/.ysu_hw_profile"
mkdir -p "$OUT"
note() {  # the GPU's clock, temperature, power and load; games; long jobs beside
  echo "# $(date '+%F %T') gpu: $(nvidia-smi --query-gpu=clocks.sm,temperature.gpu,power.draw,utilization.gpu --format=csv,noheader); sober: $(pgrep -x sober >/dev/null && echo running || echo none), steam: $(pgrep -x steam >/dev/null && echo running || echo none); niceness-15 processes: $(ps -eo ni,comm | grep -c '^ *15 ')"
}
run() {  # run <raw file> <runner> <arguments...>
  local f="$1"; shift
  { note; python3 "$@"; echo "# exit $?"; note; } >> "$OUT/$f" 2>&1
}

# Run first, before this script, with its own notes and no exit line (it
# ends with "all as known", which run_golay.py prints only when every count
# is the known one, just before it exits 0):
#   python3 $G aff gpu 82 82 20 --launch-times 1   > raw/aff_gpu_82_first.txt

# 1. Elimination and the affine search on the GPU, two rounds (aff elim,
#    elim aff), at depth 20 (1,048,576 threads).
for r in 1 2; do
  if [ $r = 2 ]; then order="elim aff"; else order="aff elim"; fi
  for m in $order; do
    echo "## round $r $m" >> "$OUT/aff_elim_gpu.txt"
    run aff_elim_gpu.txt $G $m gpu 4 70 20
  done
done

# 2. The same on 30 CPU processes at depth 16.
for r in 1 2; do
  if [ $r = 2 ]; then order="elim aff"; else order="aff elim"; fi
  for m in $order; do
    echo "## round $r $m" >> "$OUT/aff_elim_cpu.txt"
    run aff_elim_cpu.txt $G $m cpu 4 70 16 --jobs 30
  done
done

# 3. Longer lengths on the GPU, every launch of a second or more shown.
run aff_gpu_72_76.txt $G aff gpu 72 76 20 --launch-times 1
run aff_gpu_82.txt $G aff gpu 82 82 20 --launch-times 1

# 4. Length 64 in three parts, which must add up to the whole length.
for p in 0:300000 300000:700000 700000:1048576; do
  run aff_gpu_64_parts.txt $G aff gpu 64 64 20 --prefixes $p
done

# 5. Length 100: 64 chunks of 2^20 prefixes at depth 40 drawn with seed 1,
#    the first 8 also run by elimination; then four patterned chunks, whose
#    number is h_20 .. h_39 (bit k of the number is h_(20+k)): all 0, h_k = 1
#    at even k, at odd k, and all 1.
run sample100.txt $R/scripts/sample_aff.py tools/golay 100 40 20 64 1 8 --chunks 0,0x55555,0xaaaaa,0xfffff

# Length 82 by elimination on 30 CPU processes, started by the earlier
# record's scripts/run.sh (docs/verification/golay_rebuild_2026-12-23/,
# after length 80) with that record's compiler and tools/golay, under
# nice -n 19 from a shell at niceness -4, so at 15; only the result line and
# the time it ended were kept (raw/elim_cpu_82.txt, copied here):
#   nice -n 19 python3 $G elim cpu 82 82 20 --jobs 30 2>&1 \
#     | grep -E "^ +[0-9]+ |WRONG|DIFFERS|failed|exited|COUNT"; date

# What the two GPU searches compile to; no PTX is kept.
B=$(mktemp -d); cp tools/golay/*.ysu "$B/"
sh $R/scripts/shape.sh "$B" "$Y_BIN" "$Y_GOLAY_PROFILE" "$(mktemp -d)/s" > "$OUT/shape.txt" 2>&1
rm -rf "$B"

# The check of all of it, and its controls.
python3 $R/scripts/compare.py "$OUT" $E1 $E2 --markdown > "$OUT/compare.txt"
bash $R/scripts/controls.sh > "$OUT/compare_control.txt" 2>&1
