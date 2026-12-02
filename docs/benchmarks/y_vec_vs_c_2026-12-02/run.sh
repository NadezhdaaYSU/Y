#!/bin/bash
# Build each benchmark with Y (the compiler at $Y, default -O2) and with clang
# -O2/-O3 -march=native, check that both print the same, and time each, best of
# 7 runs on one core (core 2). Then the variants of dpll.ysu's IR (variants.py),
# linked with Y's runtime ($RUNTIME, c_src/runtime.c) as Y links it.
set -e
cd "$(dirname "$0")"; O=${OUT:-/tmp/y_vec_vs_c}; mkdir -p $O
best() { b=999999; for r in 1 2 3 4 5 6 7; do t0=$(date +%s%N); taskset -c 2 "$1" > /dev/null; t1=$(date +%s%N); ms=$(( (t1 - t0) / 1000000 )); [ $ms -lt $b ] && b=$ms; done; echo $b; }
echo "clang: $(clang --version | head -1)"; echo "cpu: $(grep -m1 'model name' /proc/cpuinfo | cut -d: -f2)"
for b in seqx gather push dpll; do
  "$Y" $b.ysu -o $O/${b}_y > $O/${b}_y.log 2>&1
  clang -O2 -march=native -o $O/${b}_c2 $b.c; clang -O3 -march=native -o $O/${b}_c3 $b.c
  y=$($O/${b}_y | tr '\n' ' '); c=$($O/${b}_c2 | tr '\n' ' ')
  echo "$b: Y prints [$y], C prints [$c]"
  echo "$b ms (best of 7): Y $(best $O/${b}_y), C -O2 $(best $O/${b}_c2), C -O3 $(best $O/${b}_c3)"
done
clang -O2 -march=native -o $O/dpll_h dpll_h.c; echo "dpll with Y-style vector handles in C: $(best $O/dpll_h) ms, prints [$($O/dpll_h)]"
clang -O2 -march=native -o $O/dpll_ysem dpll_ysem.c; echo "dpll with Y's semantics in C (checked vectors, push and pop): $(best $O/dpll_ysem) ms, prints [$($O/dpll_ysem)]"
clang -O2 -march=native -DNO_CHECKS -o $O/dpll_ysem_nc dpll_ysem.c; echo "the same, its index checks off: $(best $O/dpll_ysem_nc) ms, prints [$($O/dpll_ysem_nc)]"
"$Y" dpll.ysu --emit-llvm -o $O/dpll.ll > /dev/null 2>&1
(cd $O && python3 "$OLDPWD/variants.py" dpll.ll)
for v in nocheck internal nocheck_internal nocheck_internal_noalias; do
  clang -O2 -o $O/dpll_$v $O/dpll_$v.ll "$RUNTIME" -lm -DY_NO_X11 2>/dev/null
  echo "dpll.ysu IR, $v: $(best $O/dpll_$v) ms, prints [$($O/dpll_$v | tr '\n' ' ')]"
done
