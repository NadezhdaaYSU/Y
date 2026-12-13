// Throughput and latency of scalar F64 add and multiply with and without
// AVX-512 embedded rounding ({ru-sae}, {rd-sae}), in TSC ticks per 8
// instructions: 8 independent ones (throughput) or a chain of 8 (latency).
// Build: clang -O2 rounding_cost.c -o rounding_cost; run: taskset -c 4 ./rounding_cost
#include <stdio.h>
#include <stdint.h>
#include <x86intrin.h>
#define N 100000000L
#define T(name, body) static double name(void){ uint64_t t0=__rdtsc(); for(long i=0;i<N;i++){ __asm__ volatile(body ::: "xmm0","xmm1","xmm2","xmm3","xmm4","xmm5","xmm6","xmm7","xmm8"); } return (double)(__rdtsc()-t0)/N; }
// 8 independent ops per iteration (throughput)
T(thr_plain, "vaddsd %%xmm8,%%xmm0,%%xmm0\n vaddsd %%xmm8,%%xmm1,%%xmm1\n vaddsd %%xmm8,%%xmm2,%%xmm2\n vaddsd %%xmm8,%%xmm3,%%xmm3\n vaddsd %%xmm8,%%xmm4,%%xmm4\n vaddsd %%xmm8,%%xmm5,%%xmm5\n vaddsd %%xmm8,%%xmm6,%%xmm6\n vaddsd %%xmm8,%%xmm7,%%xmm7")
T(thr_ru, "vaddsd %{ru-sae%},%%xmm8,%%xmm0,%%xmm0\n vaddsd %{ru-sae%},%%xmm8,%%xmm1,%%xmm1\n vaddsd %{ru-sae%},%%xmm8,%%xmm2,%%xmm2\n vaddsd %{ru-sae%},%%xmm8,%%xmm3,%%xmm3\n vaddsd %{ru-sae%},%%xmm8,%%xmm4,%%xmm4\n vaddsd %{ru-sae%},%%xmm8,%%xmm5,%%xmm5\n vaddsd %{ru-sae%},%%xmm8,%%xmm6,%%xmm6\n vaddsd %{ru-sae%},%%xmm8,%%xmm7,%%xmm7")
T(thr_mul_ru, "vmulsd %{ru-sae%},%%xmm8,%%xmm0,%%xmm0\n vmulsd %{ru-sae%},%%xmm8,%%xmm1,%%xmm1\n vmulsd %{ru-sae%},%%xmm8,%%xmm2,%%xmm2\n vmulsd %{ru-sae%},%%xmm8,%%xmm3,%%xmm3\n vmulsd %{ru-sae%},%%xmm8,%%xmm4,%%xmm4\n vmulsd %{ru-sae%},%%xmm8,%%xmm5,%%xmm5\n vmulsd %{ru-sae%},%%xmm8,%%xmm6,%%xmm6\n vmulsd %{ru-sae%},%%xmm8,%%xmm7,%%xmm7")
T(thr_mul, "vmulsd %%xmm8,%%xmm0,%%xmm0\n vmulsd %%xmm8,%%xmm1,%%xmm1\n vmulsd %%xmm8,%%xmm2,%%xmm2\n vmulsd %%xmm8,%%xmm3,%%xmm3\n vmulsd %%xmm8,%%xmm4,%%xmm4\n vmulsd %%xmm8,%%xmm5,%%xmm5\n vmulsd %%xmm8,%%xmm6,%%xmm6\n vmulsd %%xmm8,%%xmm7,%%xmm7")
// 8 dependent ops (latency)
T(lat_plain, "vaddsd %%xmm8,%%xmm0,%%xmm0\n vaddsd %%xmm8,%%xmm0,%%xmm0\n vaddsd %%xmm8,%%xmm0,%%xmm0\n vaddsd %%xmm8,%%xmm0,%%xmm0\n vaddsd %%xmm8,%%xmm0,%%xmm0\n vaddsd %%xmm8,%%xmm0,%%xmm0\n vaddsd %%xmm8,%%xmm0,%%xmm0\n vaddsd %%xmm8,%%xmm0,%%xmm0")
T(lat_ru, "vaddsd %{ru-sae%},%%xmm8,%%xmm0,%%xmm0\n vaddsd %{ru-sae%},%%xmm8,%%xmm0,%%xmm0\n vaddsd %{ru-sae%},%%xmm8,%%xmm0,%%xmm0\n vaddsd %{ru-sae%},%%xmm8,%%xmm0,%%xmm0\n vaddsd %{ru-sae%},%%xmm8,%%xmm0,%%xmm0\n vaddsd %{ru-sae%},%%xmm8,%%xmm0,%%xmm0\n vaddsd %{ru-sae%},%%xmm8,%%xmm0,%%xmm0\n vaddsd %{ru-sae%},%%xmm8,%%xmm0,%%xmm0")
T(lat_mul_rd, "vmulsd %{rd-sae%},%%xmm8,%%xmm0,%%xmm0\n vmulsd %{rd-sae%},%%xmm8,%%xmm0,%%xmm0\n vmulsd %{rd-sae%},%%xmm8,%%xmm0,%%xmm0\n vmulsd %{rd-sae%},%%xmm8,%%xmm0,%%xmm0\n vmulsd %{rd-sae%},%%xmm8,%%xmm0,%%xmm0\n vmulsd %{rd-sae%},%%xmm8,%%xmm0,%%xmm0\n vmulsd %{rd-sae%},%%xmm8,%%xmm0,%%xmm0\n vmulsd %{rd-sae%},%%xmm8,%%xmm0,%%xmm0")
T(lat_mul, "vmulsd %%xmm8,%%xmm0,%%xmm0\n vmulsd %%xmm8,%%xmm0,%%xmm0\n vmulsd %%xmm8,%%xmm0,%%xmm0\n vmulsd %%xmm8,%%xmm0,%%xmm0\n vmulsd %%xmm8,%%xmm0,%%xmm0\n vmulsd %%xmm8,%%xmm0,%%xmm0\n vmulsd %%xmm8,%%xmm0,%%xmm0\n vmulsd %%xmm8,%%xmm0,%%xmm0")
T(thr_pd_ru, "vaddpd %{ru-sae%},%%zmm8,%%zmm0,%%zmm0\n vaddpd %{ru-sae%},%%zmm8,%%zmm1,%%zmm1\n vaddpd %{ru-sae%},%%zmm8,%%zmm2,%%zmm2\n vaddpd %{ru-sae%},%%zmm8,%%zmm3,%%zmm3\n vaddpd %{ru-sae%},%%zmm8,%%zmm4,%%zmm4\n vaddpd %{ru-sae%},%%zmm8,%%zmm5,%%zmm5\n vaddpd %{ru-sae%},%%zmm8,%%zmm6,%%zmm6\n vaddpd %{ru-sae%},%%zmm8,%%zmm7,%%zmm7")
int main(void){
  for(int r=0;r<3;r++)
  printf("TSC ticks per 8 ops: thr plain add %.2f, thr ru add %.2f, thr plain mul %.2f, thr ru mul %.2f | lat plain add %.2f, lat ru add %.2f, lat plain mul %.2f, lat rd mul %.2f | thr ru addpd zmm %.2f\n",
    thr_plain(), thr_ru(), thr_mul(), thr_mul_ru(), lat_plain(), lat_ru(), lat_mul(), lat_mul_rd(), thr_pd_ru());
}
