#!/bin/bash
# Every command of this record, from the repository root, with the release
# compiler built from the current sources (cargo build --release).
# Each command ran under
#   systemd-run --user --scope -q -p MemoryMax=12G -p MemorySwapMax=0
# (6G for the short plain runs) with a hard timeout; the long elimination runs
# (66 and up) also under nice -n 19, from a shell at niceness -4, so at 15.
# TMPDIR pointed at a scratch folder.
set -e
G=tools/golay/run_golay.py
OUT=${OUT:-raw}
mkdir -p "$OUT"

# raw/earlier/ came from an earlier version of run_golay.py, the same search
# files and the same arguments as these (the CPU one stopped by hand during 56):
#   python3 $G hv gpu 4 50 10              > raw/earlier/hv_gpu_4_50.txt
#   python3 $G hv cpu 4 56 10 --jobs 30    > raw/earlier/hv_cpu_4_56.txt

# The plain search and its Python reference, small lengths.
python3 $G plain cpu 4 28 6 --jobs 4 > "$OUT/plain_cpu_4_28.txt" 2>&1
python3 $G plain gpu 4 28 8           > "$OUT/plain_gpu_4_28.txt" 2>&1
python3 tools/golay/golay_ref.py 20 20 > "$OUT/ref_plain_20_20.txt" 2>&1

# CPU, 30 processes (here beside the run at 74): plain 30..34, the quad walk
# 4..54, elimination 4..64, then the Python quad reference 4..40.
{
  python3 $G plain cpu 30 34 8 --jobs 30
  python3 $G hv cpu 4 54 10 --jobs 30
  python3 $G elim cpu 4 64 16 --jobs 30
  python3 tools/golay/golay_hv_ref.py 4 6 8 10 12 14 16 18 20 22 24 26 28 30 32 34 36 38 40
} > "$OUT/cpu.txt" 2>&1

# GPU: the plain search at 30..34 without --chunk (refused: that kernel takes
# no offset, so all 2^25 prefixes must fit in one launch), then the quad walk
# at 4..50; then the plain search again with --chunk covering every prefix.
{
  python3 $G plain gpu 30 34 9 || true
  python3 $G hv gpu 4 50 10
} > "$OUT/gpu.txt" 2>&1
python3 $G plain gpu 30 34 9 --chunk 33554432 > "$OUT/plain_gpu_30_34.txt" 2>&1

# The long elimination runs (only the result lines were kept).
for n in 66 68 70 74; do
  nice -n 19 python3 $G elim cpu $n $n 18 --jobs 30 2>&1 | grep -E "^ +[0-9]+ |WRONG|DIFFERS|failed|exited"
done > "$OUT/elim_cpu_66_74.txt"
for n in 80 82; do   # running when the record was committed
  nice -n 19 python3 $G elim cpu $n $n 20 --jobs 30 2>&1 | grep -E "^ +[0-9]+ |WRONG|DIFFERS|failed|exited|COUNT"
  date
done > "$OUT/elim_cpu_80_82.txt"

# What the quad walk compiles to (PTX counts, ptxas -v, popcnt natively).
# In a scratch folder holding golay_bits.ysu, golay_hv.ysu, golay_hv_gpu.ysu,
# golay_hv_cpu.ysu and a copy of the repository's .ysu_hw_profile:
#   Y golay_hv_gpu.ysu --emit-ptx -o kernel.ptx
#   grep -cE 'mul\.lo\.[su]64' kernel.ptx; grep -c 'begin popc' kernel.ptx
#   grep -cE '^\s*popc\.' kernel.ptx
#   awk '/begin popc/{b=NR} /end popc/{print NR-b-1}' kernel.ptx | sort -u
#   ptxas -arch=sm_89 -O3 -v kernel.ptx -o kernel.cubin
#   Y golay_hv_cpu.ysu -o run; objdump -d run | grep -cw popcnt
# (written to raw/ptx_and_native_shape.txt; the PTX itself is not kept)

# The check of all of it.
python3 docs/verification/golay_rebuild_2026-12-23/scripts/compare.py "$OUT" --markdown > "$OUT/compare.txt"
