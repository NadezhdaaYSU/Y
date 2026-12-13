// MPFI 1.5.4 on MPFR, at 53 bits of precision.

#include <mpfi.h>
#include <stdint.h>
#include <string.h>
static inline uint64_t mix(uint64_t a, double x) { uint64_t b; memcpy(&b, &x, 8); return ((a << 1) | (a >> 63)) ^ b; }
static inline double out(uint64_t a) { double d; memcpy(&d, &a, 8); return d; }

static double ends(mpfi_t r, double *lo) { *lo = mpfr_get_d(&r->left, MPFR_RNDD); return mpfr_get_d(&r->right, MPFR_RNDU); }

double m_poly(int32_t n, int32_t which) {
  mpfi_t x, p; mpfi_init2(x, 53); mpfi_init2(p, 53);
  double h = 2.0 / (double)n;
  uint64_t acc_lo = 0, acc_hi = 0;
  for (int32_t k = 0; k < n; k++) {
    double a = (double)k * h - 1.0;
    mpfi_interv_d(x, a, a + h);
    mpfi_set_d(p, 0.5);
    mpfi_mul(p, p, x); mpfi_add_d(p, p, -0.75);
    mpfi_mul(p, p, x); mpfi_add_d(p, p, 1.25);
    mpfi_mul(p, p, x); mpfi_add_d(p, p, -0.375);
    mpfi_mul(p, p, x); mpfi_add_d(p, p, 2.0);
    mpfi_mul(p, p, x); mpfi_add_d(p, p, -1.5);
    mpfi_mul(p, p, x); mpfi_add_d(p, p, 0.625);
    mpfi_mul(p, p, x); mpfi_add_d(p, p, -0.25);
    mpfi_mul(p, p, x); mpfi_add_d(p, p, 3.0);
    double lo, hi = ends(p, &lo);
    acc_lo = mix(acc_lo, lo); acc_hi = mix(acc_hi, hi);
  }
  mpfi_clear(x); mpfi_clear(p);
  return out(which == 0 ? acc_lo : acc_hi);
}

double m_add(int32_t n, int32_t which) {
  mpfi_t x, y, r; mpfi_init2(x, 53); mpfi_init2(y, 53); mpfi_init2(r, 53);
  mpfi_interv_d(y, 0.75, 1.25);
  double h = 2.0 / (double)n;
  uint64_t acc_lo = 0, acc_hi = 0;
  for (int32_t k = 0; k < n; k++) {
    double a = (double)k * h;
    mpfi_interv_d(x, a, a + h);
    mpfi_add(r, x, y);
    double lo, hi = ends(r, &lo);
    acc_lo = mix(acc_lo, lo); acc_hi = mix(acc_hi, hi);
  }
  mpfi_clear(x); mpfi_clear(y); mpfi_clear(r);
  return out(which == 0 ? acc_lo : acc_hi);
}

double m_mul(int32_t n, int32_t which) {
  mpfi_t x, y, r; mpfi_init2(x, 53); mpfi_init2(y, 53); mpfi_init2(r, 53);
  mpfi_interv_d(y, 0.75, 1.25);
  double h = 2.0 / (double)n;
  uint64_t acc_lo = 0, acc_hi = 0;
  for (int32_t k = 0; k < n; k++) {
    double a = (double)k * h;
    mpfi_interv_d(x, a, a + h);
    mpfi_mul(r, x, y);
    double lo, hi = ends(r, &lo);
    acc_lo = mix(acc_lo, lo); acc_hi = mix(acc_hi, hi);
  }
  mpfi_clear(x); mpfi_clear(y); mpfi_clear(r);
  return out(which == 0 ? acc_lo : acc_hi);
}

double m_div(int32_t n, int32_t which) {
  mpfi_t x, y, r; mpfi_init2(x, 53); mpfi_init2(y, 53); mpfi_init2(r, 53);
  mpfi_interv_d(y, 0.75, 1.25);
  double h = 2.0 / (double)n;
  uint64_t acc_lo = 0, acc_hi = 0;
  for (int32_t k = 0; k < n; k++) {
    double a = (double)k * h;
    mpfi_interv_d(x, a, a + h);
    mpfi_div(r, x, y);
    double lo, hi = ends(r, &lo);
    acc_lo = mix(acc_lo, lo); acc_hi = mix(acc_hi, hi);
  }
  mpfi_clear(x); mpfi_clear(y); mpfi_clear(r);
  return out(which == 0 ? acc_lo : acc_hi);
}

double m_sqrt(int32_t n, int32_t which) {
  mpfi_t x, y, r; mpfi_init2(x, 53); mpfi_init2(y, 53); mpfi_init2(r, 53);
  mpfi_interv_d(y, 0.75, 1.25);
  double h = 2.0 / (double)n;
  uint64_t acc_lo = 0, acc_hi = 0;
  for (int32_t k = 0; k < n; k++) {
    double a = (double)k * h;
    mpfi_interv_d(x, a, a + h);
    mpfi_sqrt(r, x);
    double lo, hi = ends(r, &lo);
    acc_lo = mix(acc_lo, lo); acc_hi = mix(acc_hi, hi);
  }
  mpfi_clear(x); mpfi_clear(y); mpfi_clear(r);
  return out(which == 0 ? acc_lo : acc_hi);
}
