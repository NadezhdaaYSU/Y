#!/bin/sh
# Builds both benchmarks from the sources in this folder. Arguments: the Y
# compiler, the MPFI prefix, the CUDA folder (bin/ptxas, bin/nvcc, include,
# lib64). Writes a .ysu_hw_profile here from ../profile with SM 8.9.
set -e
Y="$1"; MPFI="$2"; CUDA="$3"
sed 's/^SM_VERSION=.*/SM_VERSION=8.9/; s/^COMPUTE_CAPABILITY=.*/COMPUTE_CAPABILITY=8.9/' ../profile > .ysu_hw_profile
"$Y" bench.ysu --emit-llvm -o bench.ll > y_build.log 2>&1
clang -O2 -c -Wno-override-module bench.ll -o bench_y.o
clang -O2 -c plain.c -o plain.o
clang -O2 -I"$MPFI/include" -c mpfi.c -o mpfi.o
clang -O2 -c driver.c -o driver.o
clang -o bench driver.o bench_y.o plain.o mpfi.o "$MPFI/lib/libmpfi.a" -lmpfr -lgmp -lm
"$Y" k.ysu --emit-ptx -o k.ptx > y_gpu_build.log 2>&1
"$CUDA/bin/ptxas" -arch=sm_89 -O3 k.ptx -o k.cubin
"$CUDA/bin/nvcc" -arch=sm_89 -cubin -O3 -o ref.cubin ref.cu
gcc -O2 -std=c11 -I"$CUDA/include" host.c bench_y.o -o host -L"$CUDA/lib64" -lcuda -lm
# Run: ./bench 15 > cpu.csv; ./host k.cubin ref.cubin 21 22 > gpu.csv
