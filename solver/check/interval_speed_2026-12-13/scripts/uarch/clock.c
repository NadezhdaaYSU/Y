// The core clock against the TSC: a chain of dependent integer adds, one
// per cycle. Build: clang -O2 clock.c -o clock; run: taskset -c 4 ./clock
#include <stdio.h>
#include <stdint.h>
#include <time.h>
#include <x86intrin.h>
static double now(void) { struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec + t.tv_nsec * 1e-9; }
int main(void){
  long n = 400000000L; uint64_t x = 0;
  for (int r = 0; r < 3; r++) {
    double t0 = now(); uint64_t c0 = __rdtsc();
    for (long i = 0; i < n; i++) __asm__ volatile("add $1,%0\n add $1,%0\n add $1,%0\n add $1,%0" : "+r"(x));
    double t1 = now(); uint64_t c1 = __rdtsc();
    printf("core GHz %.3f, TSC GHz %.3f\n", 4.0 * n / (t1 - t0) / 1e9, (c1 - c0) / (t1 - t0) / 1e9);
  }
}
