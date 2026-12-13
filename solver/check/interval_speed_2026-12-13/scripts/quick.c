// Quick timing of Y's interval kernels only (exploration, not a record run).
#include <stdint.h>
#include <stdio.h>
#include <string.h>
#include <time.h>
double poly_iv(int32_t, int32_t); double add_iv(int32_t, int32_t); double mul_iv(int32_t, int32_t);
double div_iv(int32_t, int32_t); double sqrt_iv(int32_t, int32_t);
static double now(void) { struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec + t.tv_nsec * 1e-9; }
static uint64_t bits(double x) { uint64_t b; memcpy(&b, &x, 8); return b; }
int main(void) {
  struct { const char *n; double (*f)(int32_t, int32_t); int32_t k; } v[] = {
    {"poly", poly_iv, 1 << 20}, {"add", add_iv, 1 << 22}, {"mul", mul_iv, 1 << 22}, {"div", div_iv, 1 << 22}, {"sqrt", sqrt_iv, 1 << 22}};
  for (int i = 0; i < 5; i++) {
    double best = 1e9; uint64_t h = 0;
    for (int r = 0; r < 15; r++) { double t0 = now(); double x = v[i].f(v[i].k, r & 1); double t1 = now();
      if ((t1 - t0) * 1e9 / v[i].k < best) best = (t1 - t0) * 1e9 / v[i].k; h ^= bits(x); }
    printf("%s %.3f %016llx\n", v[i].n, best, (unsigned long long)h);
  }
}
