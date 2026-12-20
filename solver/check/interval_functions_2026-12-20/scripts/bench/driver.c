// The CPU interval-function benchmark (record
// solver/check/interval_functions_2026-12-20/).
//
// First the check: for every function and every one of CHECK_N points, Y's
// interval must hold MPFI's (the tightest F64 interval holding the true
// value); how many F64s each Y end lies beyond MPFI's is counted, and so is
// how often libm's double lies outside Y's interval (for information: a
// double is not an interval). Then ROUNDS rounds: each runs every variant
// once, in an order shuffled per round (fixed seed), and prints one CSV line
// per run. Y and libm run N points, MPFI N_MPFI.
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

typedef double (*fn)(int32_t, int32_t);
typedef double (*endfn)(double, int32_t);
typedef void (*mendfn)(double, double *, double *);
#define D(f) double y_##f(int32_t, int32_t); double y_##f##_end(double, int32_t); \
  double c_##f(int32_t, int32_t); double m_##f(int32_t, int32_t); void m_##f##_end(double, double *, double *);
D(sin) D(cos) D(tan) D(log) D(exp)

typedef struct { const char *name; double base, width; fn y, c, m; endfn ye; mendfn me; double (*libm)(double); } F;
static F fs[] = {
  {"sin", -4.0, 8.0, y_sin, c_sin, m_sin, y_sin_end, m_sin_end, sin},
  {"cos", -4.0, 8.0, y_cos, c_cos, m_cos, y_cos_end, m_cos_end, cos},
  {"tan", -4.0, 8.0, y_tan, c_tan, m_tan, y_tan_end, m_tan_end, tan},
  {"log", 0.0625, 8.0, y_log, c_log, m_log, y_log_end, m_log_end, log},
  {"exp", -16.0, 32.0, y_exp, c_exp, m_exp, y_exp_end, m_exp_end, exp},
};
#define NF 5

static uint64_t bits(double x) { uint64_t b; memcpy(&b, &x, 8); return b; }
static int64_t ord(double x) { uint64_t b = bits(x); return (b >> 63) ? -(int64_t)(b & 0x7FFFFFFFFFFFFFFFull) : (int64_t)b; }
static double now(void) { struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec + t.tv_nsec * 1e-9; }

int main(int argc, char **argv) {
  int rounds = argc > 1 ? atoi(argv[1]) : 15;
  int32_t n = 1 << 20, n_mpfi = 1 << 16, check_n = 1 << 16;
  int bad = 0;
  for (int i = 0; i < NF; i++) {
    F *f = &fs[i];
    double h = f->width / check_n;
    long outside = 0, libm_out = 0, nai = 0;
    int64_t worst_lo = 0, worst_hi = 0;
    for (int32_t k = 0; k < check_n; k++) {
      double a = (double)k * h + f->base;
      double ylo = f->ye(a, 0), yhi = f->ye(a, 1), mlo, mhi;
      f->me(a, &mlo, &mhi);
      if (isnan(ylo) || isnan(yhi)) { nai++; continue; }
      if (!(ylo <= mlo && mhi <= yhi)) { outside++; continue; }
      int64_t el = ord(mlo) - ord(ylo), eh = ord(yhi) - ord(mhi);
      if (el > worst_lo) worst_lo = el;
      if (eh > worst_hi) worst_hi = eh;
      double v = f->libm(a);
      if (!(ylo <= v && v <= yhi)) libm_out++;
    }
    printf("check,%s,%d,points_not_holding_mpfi=%ld,nai=%ld,largest_excess_lo=%lld,largest_excess_hi=%lld,libm_outside_y=%ld\n",
           f->name, check_n, outside, nai, (long long)worst_lo, (long long)worst_hi, libm_out);
    if (outside || nai) bad++;
  }
  if (bad) { fprintf(stderr, "%d functions failed the check; nothing timed\n", bad); return 1; }
  printf("run,round,position,work,variant,n,seconds,ns_per_element,result\n");
  uint64_t s = 20261220;
  int order[3 * NF];
  volatile double sink = 0;
  for (int r = 0; r < rounds; r++) {
    for (int i = 0; i < 3 * NF; i++) order[i] = i;
    for (int i = 3 * NF - 1; i > 0; i--) {
      s = s * 6364136223846793005ull + 1442695040888963407ull;
      int j = (int)((s >> 33) % (uint64_t)(i + 1));
      int t = order[i]; order[i] = order[j]; order[j] = t;
    }
    for (int p = 0; p < 3 * NF; p++) {
      F *f = &fs[order[p] / 3];
      int v = order[p] % 3;
      fn g = v == 0 ? f->y : v == 1 ? f->c : f->m;
      const char *name = v == 0 ? "y_interval" : v == 1 ? "libm_double" : "mpfi";
      int32_t m = v == 2 ? n_mpfi : n;
      double t0 = now();
      double res = g(m, 1);
      double t1 = now();
      sink += res;
      printf("run,%d,%d,%s,%s,%d,%.9f,%.4f,%016llx\n", r, p, f->name, name, m, t1 - t0, (t1 - t0) * 1e9 / m,
             (unsigned long long)bits(res));
    }
  }
  return 0;
}
