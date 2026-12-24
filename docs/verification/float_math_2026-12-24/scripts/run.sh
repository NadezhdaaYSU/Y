#!/bin/bash
# Every measurement of this record. Run from the repository root with the
# release compiler of this commit (cargo build --release) and the
# repository's .ysu_hw_profile, under
#   systemd-run --user --scope -q -p MemoryMax=24G -p MemorySwapMax=0
# usage: run.sh WORK PART...     WORK is a scratch folder; `build` comes first
# Needs clang, rustc, MPFR, numpy, ptxas and nvcc (for CUDA's own functions).
set -eu
R=$PWD/docs/verification/float_math_2026-12-24
OUT=${OUT:-$R/raw} S=$R/scripts Y=$PWD/target/release/Y ROOT=$PWD
W=$1; shift
JOBS=${JOBS:-30} SECONDS_EACH=${SECONDS_EACH:-55}
mkdir -p "$OUT" "$W"
note() { # the GPU's clock, temperature, power and load; games; the load of the CPU
  echo "# $(date '+%F %T') gpu: $(nvidia-smi --query-gpu=clocks.sm,temperature.gpu,power.draw,utilization.gpu --format=csv,noheader); sober: $(pgrep -x sober >/dev/null && echo running || echo none), steam: $(pgrep -x steam >/dev/null && echo running || echo none); load $(cut -d' ' -f1 /proc/loadavg)"
}
each() { # each FILE COMMAND < argument lines: JOBS at a time, the output sorted
  local f="$OUT/$1"; shift
  note > "$f"
  xargs -P "$JOBS" -L 1 "$@" | sort -V >> "$f" || echo "# a command failed" >> "$f"
  note >> "$f"
}
seeds() { for f in $1; do for s in $(seq "$2"); do echo "$f $SECONDS_EACH $s"; done; done; }
cd "$W"
for part in "$@"; do
  echo "== $part"
  case $part in
  build)
    cp "$ROOT/.ysu_hw_profile" "$S"/*.c "$S"/common.h "$S"/*.py "$S"/*.ysu "$S"/*.rs .
    python3 kernels.py; python3 library.py "$ROOT"; python3 speed.py
    for f in funcs forced scan fast text hash; do "$Y" $f.ysu --emit-llvm -o $f.ll > $f.log 2>&1 || { tail -5 $f.log; exit 1; }; done
    for f in kernels hashgpu speed; do "$Y" $f.ysu --emit-ptx -o $f.ptx > $f.log 2>&1 || { tail -5 $f.log; exit 1; }; done
    C="clang -O2 -march=native -w" M="-lmpfr -lgmp -lm"
    # forced.ll, scan.ll and text.ll each hold a whole library, so each
    # program links one of them; `main` is the program's.
    for f in funcs forced scan fast text hash; do sed -i 's/@main(/@ysu_unused_main(/' $f.ll; $C -c $f.ll -o $f.o; done
    $C f64.c funcs.o -o f64 $M; $C f64.c forced.o -o f64forced $M
    $C f32.c funcs.o -o f32 $M; $C powf.c funcs.o -o powf $M
    $C buffers.c funcs.o -o buffers $M; $C speed_cpu.c funcs.o -o speed_cpu $M
    $C rate.c funcs.o scan.o fast.o -o rate $M
    rustc -O -A warnings text.rs -o text -C link-arg=text.o -C link-arg=-lm
    $C -fPIC -c hash.ll -o hash.o; gcc -O2 -fPIC -shared -fopenmp many.c hash.o -o libhash.so -lm
    nvcc -ptx -O3 -arch=sm_89 -o speed_cuda.ptx speed.cu
    cp speed.ptx speed_y.ptx
    { clang --version | head -1; gcc --version | head -1; rustc --version; nvcc --version | sed -n 4p
      echo '#include <mpfr.h>
#include <stdio.h>
int main(){printf("MPFR %s\n",mpfr_get_version());}' > v.c; clang v.c -o v -lmpfr && ./v
      ldd --version | head -1; uname -r; grep -m1 'model name' /proc/cpuinfo | cut -d: -f2 | xargs; nvidia-smi --query-gpu=name,driver_version --format=csv,noheader
      grep -v '^//' "$ROOT/src/stdlib/math.ysu" | sha256sum | sed 's/-/src\/stdlib\/math.ysu without its comment lines/'; } > "$OUT/tools.txt"
    ;;
  f64) seeds "exp log sin cos pow" $((JOBS / 5)) | each f64.txt ./f64 ;;
  forced) seeds "exp log sin cos pow" $((JOBS / 5)) | each f64_slow_path.txt ./f64forced ;;
  rate) seeds "exp log sin cos pow" $((JOBS / 5)) | each rate.txt ./rate
    python3 "$S/hard.py" "$ROOT" | ./rate given >> "$OUT/rate.txt" ;;
  powf) for s in $(seq "$JOBS"); do echo "$SECONDS_EACH $s"; done | each f32_pow.txt ./powf ;;
  f32) for f in exp log sin cos sqrt; do for s in $(seq 0 $((JOBS - 1))); do echo "$f $s $JOBS"; done; done | each f32_all.txt ./f32 ;;
  text64) for s in $(seq "$JOBS"); do echo "64 $SECONDS_EACH $s"; done | each text64.txt ./text ;;
  text32) for s in $(seq 0 255); do echo "32 $((s * 16777216)) $(((s + 1) * 16777216))"; done | each text32.txt ./text ;;
  gpu)
    { note; python3 gpu_bits.py all; ./buffers write 4194304; python3 gpu_bits.py buffers 4194304; ./buffers check 4194304
      python3 gpu_bits.py text; note; } > "$OUT/gpu_bits.txt"
    rm -f ./*.x ./*.y ./*.z ./*.gpu ;;
  shape) python3 "$S/shape.py" > "$OUT/shape.txt" ;;
  speed_cpu) { note; taskset -c 3 ./speed_cpu 15; note; } > "$OUT/speed_cpu.txt" ;;
  speed_gpu) python3 speed_gpu.py 10 > "$OUT/speed_gpu.txt" ;;
  *) echo "no part $part"; exit 2 ;;
  esac
done
