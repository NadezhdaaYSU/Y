#!/bin/sh
# Builds the GPU benchmark from the sources in this folder. Arguments: the Y
# compiler, the CUDA folder (holding bin/ptxas, bin/nvcc, include, lib64).
# Needs a .ysu_hw_profile here naming SM 8.9 (the record's scripts/profile
# with SM_VERSION=8.9 and COMPUTE_CAPABILITY=8.9).
set -e
Y="$1"; CUDA="$2"
"$Y" k.ysu --emit-ptx -o k.ptx > y_build.log 2>&1
"$CUDA/bin/ptxas" -arch=sm_89 -O3 k.ptx -o k.cubin
"$CUDA/bin/nvcc" -arch=sm_89 -cubin -O3 -o ref.cubin ref.cu
"$CUDA/bin/nvcc" -arch=sm_89 -ptx -O3 -o ref.ptx ref.cu
gcc -O2 -std=c11 -I"$CUDA/include" host.c -o host -L"$CUDA/lib64" -lcuda -lm
# The CPU's checksum of the same intervals, from Y's LLVM backend.
"$Y" cpu_check.ysu --emit-llvm -o cpu_check.ll > y_cpu_build.log 2>&1
clang -O2 -Wno-override-module cpu_main.c cpu_check.ll -o cpu_check
# Run: ./host k.cubin ref.cubin 21 22 20261212 > run1.csv; ./cpu_check
