// MPFI 1.5.4 (on MPFR) at 53 bits: f of the point interval [a, a], whose
// ends MPFR rounds correctly outward, so each is the tightest F64 interval.
#include <mpfi.h>
#include <stdint.h>
#include <string.h>
static inline uint64_t mix(uint64_t a, double x) { uint64_t b; memcpy(&b, &x, 8); return ((a << 1) | (a >> 63)) ^ b; }
static inline double out(uint64_t a) { double d; memcpy(&d, &a, 8); return d; }
#define M(f, base, width) \
  double m_##f(int32_t n, int32_t which) { \
    mpfi_t x, r; mpfi_init2(x, 53); mpfi_init2(r, 53); \
    double h = width / (double)n; uint64_t acc_lo = 0, acc_hi = 0; \
    for (int32_t k = 0; k < n; k++) { \
      double a = (double)k * h + base; mpfi_interv_d(x, a, a); mpfi_##f(r, x); \
      acc_lo = mix(acc_lo, mpfr_get_d(&r->left, MPFR_RNDD)); \
      acc_hi = mix(acc_hi, mpfr_get_d(&r->right, MPFR_RNDU)); } \
    mpfi_clear(x); mpfi_clear(r); return out(which == 0 ? acc_lo : acc_hi); } \
  void m_##f##_end(double a, double *lo, double *hi) { \
    mpfi_t x, r; mpfi_init2(x, 53); mpfi_init2(r, 53); mpfi_interv_d(x, a, a); mpfi_##f(r, x); \
    *lo = mpfr_get_d(&r->left, MPFR_RNDD); *hi = mpfr_get_d(&r->right, MPFR_RNDU); \
    mpfi_clear(x); mpfi_clear(r); }
M(sin, -4.0, 8.0) M(cos, -4.0, 8.0) M(tan, -4.0, 8.0) M(log, 0.0625, 8.0) M(exp, -16.0, 32.0)
