#!/bin/bash
# Every command of this record, from the repository root, with the release
# compiler built from this commit's sources (cargo build --release) and the
# repository's .ysu_hw_profile. Each run_golay.py command ran under
#   systemd-run --user --scope -q -p MemoryMax=6G -p MemorySwapMax=0
# with a hard timeout, and TMPDIR pointed at a scratch folder.
set -u
R=docs/verification/golay_gpu_2026-12-24
OUT=${OUT:-$R/raw}
G=tools/golay/run_golay.py
export Y_BIN="$PWD/target/release/Y" Y_GOLAY_PROFILE="$PWD/.ysu_hw_profile"
mkdir -p "$OUT"
note() {  # the GPU's clock, temperature and power; games; the long search beside
  echo "# $(date '+%F %T') gpu: $(nvidia-smi --query-gpu=clocks.sm,temperature.gpu,power.draw,utilization.gpu --format=csv,noheader); sober: $(pgrep -x sober >/dev/null && echo running || echo none), steam: $(pgrep -x steam >/dev/null && echo running || echo none); niceness-15 processes: $(ps -eo ni,comm | grep -c '^ *15 ')"
}
run() {  # run <raw file> <runner> <arguments...>
  local f="$1"; shift
  { note; python3 "$@"; echo "# exit $?"; note; } >> "$OUT/$f" 2>&1
}

# Variant A of the quad walk is tools/golay as committed in ab47d5e, whose
# golay_bits.ysu counts bits with the usual trick; variant B is this commit's,
# with popcount_u64. Only golay_bits.ysu differs for the quad walk.
A=$(mktemp -d); mkdir -p "$A/tools/golay"
for f in golay_bits.ysu golay_hv.ysu golay_hv_cpu.ysu golay_hv_gpu.ysu run_golay.py; do
  git show "ab47d5e:tools/golay/$f" > "$A/tools/golay/$f"
done

# 0. Every short length once: elimination on the GPU (new), the quad walk (B).
run elim_gpu_4_46.txt $G elim gpu 4 46 10
run hv_gpu_B_4_38.txt $G hv gpu 4 38 10

# 1. The quad walk on the GPU, A and B interleaved, three rounds (A B, B A, A B).
for r in 1 2 3; do
  if [ $r = 2 ]; then order="B A"; else order="A B"; fi
  for v in $order; do
    echo "## round $r variant $v" >> "$OUT/hv_gpu_ab.txt"
    if [ $v = A ]; then run hv_gpu_ab.txt "$A/tools/golay/run_golay.py" hv gpu 40 44 10
    else run hv_gpu_ab.txt $G hv gpu 40 44 10; fi
  done
done

# 2. Elimination on 30 processes and on the GPU, two rounds (cpu gpu, gpu cpu).
for r in 1 2; do
  if [ $r = 2 ]; then order="gpu cpu"; else order="cpu gpu"; fi
  for w in $order; do
    echo "## round $r $w" >> "$OUT/elim_cpu_gpu.txt"
    if [ $w = cpu ]; then run elim_cpu_gpu.txt $G elim cpu 48 64 16 --jobs 30
    else run elim_cpu_gpu.txt $G elim gpu 48 64 20; fi
  done
done

# 3. Longer lengths on the GPU; then 56 again, 1,024 prefixes per launch, with
#    the time of every launch of half a second or more.
run elim_gpu_66_70.txt $G elim gpu 66 70 20
run elim_gpu_56_launches.txt $G elim gpu 56 56 20 --chunk 1024 --launch-times 0.5
run elim_gpu_74.txt $G elim gpu 74 74 20
run elim_gpu_82.txt $G elim gpu 82 82 20

# Run before the others, before --launch-times existed (same code otherwise):
# the depth of the prefixes at 56, only the result lines kept.
#   for d in 14 16 18 20 22; do
#     python3 $G elim gpu 56 56 $d 2>&1 | grep -E "^ +56|GPU:|WRONG|fail"
#   done > "$OUT/elim_gpu_56_depths.txt"

# Length 80 on 30 processes at nice 15, started by the earlier record's
# scripts/run.sh (docs/verification/golay_rebuild_2026-12-23/) with the
# compiler and tools/golay of that record; only the result lines were kept:
#   nice -n 19 python3 $G elim cpu 80 80 20 --jobs 30 2>&1 \
#     | grep -E "^ +[0-9]+ |WRONG|DIFFERS|failed|exited|COUNT"; date
# (written to raw/elim_cpu_80.txt)

# What the searches compile to (PTX counts and ptxas -v); no PTX is kept.
B=$(mktemp -d); cp tools/golay/*.ysu "$B/"
sh $R/scripts/shape.sh "$A/tools/golay" "$B" "$Y_BIN" "$Y_GOLAY_PROFILE" "$(mktemp -d)/s" > "$OUT/shape.txt" 2>&1

# The check of all of it, and its controls.
python3 $R/scripts/compare.py "$OUT" docs/verification/golay_rebuild_2026-12-23/raw --markdown > "$OUT/compare.txt"
bash $R/scripts/controls.sh > "$OUT/compare_control.txt" 2>&1
rm -rf "$A" "$B"
