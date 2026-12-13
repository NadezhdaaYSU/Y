// Interleaved timing of every variant (solver/check/interval_2026-12-12/).
// First every variant is checked: the interval variants of a workload must
// give the same sums of low and high ends, bit for bit (each is tightest for
// these operations), and Y's plain F64 must equal C's plain double. Then
// ROUNDS rounds: each round runs every variant once, in an order shuffled per
// round (fixed seed), and prints one CSV line per run.
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

typedef double (*fn)(int32_t, int32_t);
#define D(n) double n(int32_t, int32_t);
D(poly_iv) D(poly_f64) D(add_iv) D(mul_iv) D(div_iv) D(sqrt_iv) D(add_f64) D(mul_f64) D(div_f64)
D(c_poly_f64) D(c_add_f64) D(c_mul_f64) D(c_div_f64) D(c_sqrt_f64)
D(b_dflt_poly) D(b_dflt_add) D(b_dflt_mul) D(b_dflt_div) D(b_dflt_sqrt)
D(b_fast_poly) D(b_fast_add) D(b_fast_mul) D(b_fast_div) D(b_fast_sqrt)
D(m_poly) D(m_add) D(m_mul) D(m_div) D(m_sqrt)

typedef struct { const char *work, *variant; fn f; int interval; int32_t n; } V;

static uint64_t bits(double x) { uint64_t b; memcpy(&b, &x, 8); return b; }
static double now(void) { struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec + t.tv_nsec * 1e-9; }

int main(int argc, char **argv) {
  int rounds = argc > 1 ? atoi(argv[1]) : 15;
  int32_t np = 1 << 20, no = 1 << 22, nm = 1 << 18;
  V v[] = {
    {"poly", "y_interval", poly_iv, 1, np}, {"poly", "y_f64", poly_f64, 0, np}, {"poly", "c_double", c_poly_f64, 0, np},
    {"poly", "boost_default", b_dflt_poly, 1, np}, {"poly", "boost_fast", b_fast_poly, 1, np}, {"poly", "mpfi", m_poly, 1, nm},
    {"add", "y_interval", add_iv, 1, no}, {"add", "y_f64", add_f64, 0, no}, {"add", "c_double", c_add_f64, 0, no},
    {"add", "boost_default", b_dflt_add, 1, no}, {"add", "boost_fast", b_fast_add, 1, no}, {"add", "mpfi", m_add, 1, nm},
    {"mul", "y_interval", mul_iv, 1, no}, {"mul", "y_f64", mul_f64, 0, no}, {"mul", "c_double", c_mul_f64, 0, no},
    {"mul", "boost_default", b_dflt_mul, 1, no}, {"mul", "boost_fast", b_fast_mul, 1, no}, {"mul", "mpfi", m_mul, 1, nm},
    {"div", "y_interval", div_iv, 1, no}, {"div", "y_f64", div_f64, 0, no}, {"div", "c_double", c_div_f64, 0, no},
    {"div", "boost_default", b_dflt_div, 1, no}, {"div", "boost_fast", b_fast_div, 1, no}, {"div", "mpfi", m_div, 1, nm},
    {"sqrt", "y_interval", sqrt_iv, 1, no}, {"sqrt", "c_double", c_sqrt_f64, 0, no},
    {"sqrt", "boost_default", b_dflt_sqrt, 1, no}, {"sqrt", "boost_fast", b_fast_sqrt, 1, no}, {"sqrt", "mpfi", m_sqrt, 1, nm},
  };
  int nv = sizeof v / sizeof v[0];
  // The check, at each variant's n and at MPFI's n (so MPFI compares too).
  int bad = 0;
  for (int i = 0; i < nv; i++) {
    for (int j = 0; j < nv; j++) {
      if (strcmp(v[i].work, v[j].work) || v[i].interval != v[j].interval || j <= i) continue;
      int32_t n = v[i].n < v[j].n ? v[i].n : v[j].n;
      for (int which = 0; which < (v[i].interval ? 2 : 1); which++) {
        double a = v[i].f(n, which), b = v[j].f(n, which);
        printf("check,%s,%s,%s,%d,%d,%016llx,%016llx,%s\n", v[i].work, v[i].variant, v[j].variant, n, which,
               (unsigned long long)bits(a), (unsigned long long)bits(b), bits(a) == bits(b) ? "same" : "DIFFERENT");
        if (bits(a) != bits(b)) bad++;
      }
    }
  }
  if (bad) { fprintf(stderr, "%d checks differ; nothing timed\n", bad); return 1; }
  printf("run,round,position,work,variant,n,seconds,ns_per_iteration,result\n");
  uint64_t s = 20261212;
  int order[64];
  volatile double sink = 0;
  for (int r = 0; r < rounds; r++) {
    for (int i = 0; i < nv; i++) order[i] = i;
    for (int i = nv - 1; i > 0; i--) {
      s = s * 6364136223846793005ull + 1442695040888963407ull;
      int j = (int)((s >> 33) % (uint64_t)(i + 1));
      int t = order[i]; order[i] = order[j]; order[j] = t;
    }
    for (int p = 0; p < nv; p++) {
      V *x = &v[order[p]];
      double t0 = now();
      double res = x->f(x->n, 1);
      double t1 = now();
      sink += res;
      printf("run,%d,%d,%s,%s,%d,%.9f,%.4f,%016llx\n", r, p, x->work, x->variant, x->n, t1 - t0,
             (t1 - t0) * 1e9 / x->n, (unsigned long long)bits(res));
    }
  }
  return 0;
}
