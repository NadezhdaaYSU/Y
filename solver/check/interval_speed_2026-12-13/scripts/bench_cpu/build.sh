#!/bin/sh
# Builds the benchmark from the sources in this folder. Arguments: the Y
# compiler, the Boost include folder, the MPFI prefix.
set -e
Y="$1"; BOOST="$2"; MPFI="$3"
"$Y" bench.ysu --emit-llvm -o bench.ll > y_build.log 2>&1
clang -O2 -c -Wno-override-module bench.ll -o bench_y.o
clang -O2 -ffp-contract=off -c plain.c -o plain.o
clang++ -O2 -frounding-math -I"$BOOST" -c boost.cpp -o boost.o
clang -O2 -I"$MPFI/include" -c mpfi.c -o mpfi.o
clang -O2 -c driver.c -o driver.o
clang++ -o bench driver.o bench_y.o plain.o boost.o mpfi.o "$MPFI/lib/libmpfi.a" -lmpfr -lgmp -lm
