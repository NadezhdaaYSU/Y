// Throughput and latency of vminsd, of compares into a mask register and
// into flags, and of multiplies mixed with vminsd, in TSC ticks per 8.
// Build: clang -O2 min_compare_cost.c -o min_compare_cost; run: taskset -c 4 ./min_compare_cost
#include <stdio.h>
#include <stdint.h>
#include <x86intrin.h>
#define N 100000000L
#define R8(i) i(0) i(1) i(2) i(3) i(4) i(5) i(6) i(7)
#define T(name, body) static double name(void){ uint64_t t0=__rdtsc(); for(long i=0;i<N;i++){ __asm__ volatile(body ::: "xmm0","xmm1","xmm2","xmm3","xmm4","xmm5","xmm6","xmm7","xmm8","k1","cc"); } return (double)(__rdtsc()-t0)/N; }
#define MINT(r) "vminsd %%xmm8,%%xmm" #r ",%%xmm" #r "\n"
#define MINL(r) "vminsd %%xmm8,%%xmm0,%%xmm0\n"
#define CMPT(r) "vcmpunordsd %%xmm8,%%xmm" #r ",%%k1\n"
#define UCOT(r) "vucomisd %%xmm8,%%xmm" #r "\n"
#define MULT(r) "vmulsd %%xmm8,%%xmm" #r ",%%xmm" #r "\n"
T(thr_min, R8(MINT))
T(lat_min, R8(MINL))
T(thr_cmp, R8(CMPT))
T(thr_ucom, R8(UCOT))
T(thr_mix, MULT(0) MINT(1) MULT(2) MINT(3) MULT(4) MINT(5) MULT(6) MINT(7))
int main(void){
  for(int r=0;r<3;r++) printf("TSC per 8: thr vminsd %.2f, lat vminsd %.2f, thr vcmpunordsd->k %.2f, thr vucomisd %.2f, thr 4 mul+4 min %.2f\n", thr_min(), lat_min(), thr_cmp(), thr_ucom(), thr_mix());
}
