// Boost.Interval 1.87.0. `dflt`: interval<double> with its default policies

// (the rounding mode is set and restored around every operation). `fast`: the

// documented fast form, rounded_arith_opp with save_state_nothing inside one

// rounding scope set for the whole loop. Compiled with -frounding-math, as

// Boost's documentation requires.

#include <boost/numeric/interval.hpp>
#include <cstdint>
#include <cstring>
static inline uint64_t mix(uint64_t a, double x) { uint64_t b; std::memcpy(&b, &x, 8); return ((a << 1) | (a >> 63)) ^ b; }
static inline double out(uint64_t a) { double d; std::memcpy(&d, &a, 8); return d; }
using namespace boost::numeric;
using namespace interval_lib;

typedef interval<double> dflt;

typedef interval<double, policies<save_state<rounded_transc_opp<double> >, checking_base<double> > > protected_iv;
typedef unprotect<protected_iv>::type fast;

extern "C" double b_dflt_poly(int32_t n, int32_t which) {
  double h = 2.0 / (double)n;
  uint64_t acc_lo = 0, acc_hi = 0;
  for (int32_t k = 0; k < n; k++) {
    double a = (double)k * h - 1.0;
    dflt x(a, a + h);
    dflt r(0.5);
    r = r * x + dflt(-0.75);
    r = r * x + dflt(1.25);
    r = r * x + dflt(-0.375);
    r = r * x + dflt(2.0);
    r = r * x + dflt(-1.5);
    r = r * x + dflt(0.625);
    r = r * x + dflt(-0.25);
    r = r * x + dflt(3.0);
    acc_lo = mix(acc_lo, r.lower());
    acc_hi = mix(acc_hi, r.upper());
  }
  return out(which == 0 ? acc_lo : acc_hi);
}

extern "C" double b_dflt_add(int32_t n, int32_t which) {
  double h = 2.0 / (double)n;
  uint64_t acc_lo = 0, acc_hi = 0;
  dflt y(0.75, 1.25);
  for (int32_t k = 0; k < n; k++) {
    double a = (double)k * h;
    dflt x(a, a + h);
    dflt r = x + y;
    acc_lo = mix(acc_lo, r.lower());
    acc_hi = mix(acc_hi, r.upper());
  }
  return out(which == 0 ? acc_lo : acc_hi);
}

extern "C" double b_dflt_mul(int32_t n, int32_t which) {
  double h = 2.0 / (double)n;
  uint64_t acc_lo = 0, acc_hi = 0;
  dflt y(0.75, 1.25);
  for (int32_t k = 0; k < n; k++) {
    double a = (double)k * h;
    dflt x(a, a + h);
    dflt r = x * y;
    acc_lo = mix(acc_lo, r.lower());
    acc_hi = mix(acc_hi, r.upper());
  }
  return out(which == 0 ? acc_lo : acc_hi);
}

extern "C" double b_dflt_div(int32_t n, int32_t which) {
  double h = 2.0 / (double)n;
  uint64_t acc_lo = 0, acc_hi = 0;
  dflt y(0.75, 1.25);
  for (int32_t k = 0; k < n; k++) {
    double a = (double)k * h;
    dflt x(a, a + h);
    dflt r = x / y;
    acc_lo = mix(acc_lo, r.lower());
    acc_hi = mix(acc_hi, r.upper());
  }
  return out(which == 0 ? acc_lo : acc_hi);
}

extern "C" double b_dflt_sqrt(int32_t n, int32_t which) {
  double h = 2.0 / (double)n;
  uint64_t acc_lo = 0, acc_hi = 0;
  dflt y(0.75, 1.25);
  for (int32_t k = 0; k < n; k++) {
    double a = (double)k * h;
    dflt x(a, a + h);
    dflt r = sqrt(x);
    acc_lo = mix(acc_lo, r.lower());
    acc_hi = mix(acc_hi, r.upper());
  }
  return out(which == 0 ? acc_lo : acc_hi);
}

extern "C" double b_fast_poly(int32_t n, int32_t which) {
  protected_iv::traits_type::rounding rnd;
  double h = 2.0 / (double)n;
  uint64_t acc_lo = 0, acc_hi = 0;
  for (int32_t k = 0; k < n; k++) {
    double a = (double)k * h - 1.0;
    fast x(a, a + h);
    fast r(0.5);
    r = r * x + fast(-0.75);
    r = r * x + fast(1.25);
    r = r * x + fast(-0.375);
    r = r * x + fast(2.0);
    r = r * x + fast(-1.5);
    r = r * x + fast(0.625);
    r = r * x + fast(-0.25);
    r = r * x + fast(3.0);
    acc_lo = mix(acc_lo, r.lower());
    acc_hi = mix(acc_hi, r.upper());
  }
  return out(which == 0 ? acc_lo : acc_hi);
}

extern "C" double b_fast_add(int32_t n, int32_t which) {
  protected_iv::traits_type::rounding rnd;
  double h = 2.0 / (double)n;
  uint64_t acc_lo = 0, acc_hi = 0;
  fast y(0.75, 1.25);
  for (int32_t k = 0; k < n; k++) {
    double a = (double)k * h;
    fast x(a, a + h);
    fast r = x + y;
    acc_lo = mix(acc_lo, r.lower());
    acc_hi = mix(acc_hi, r.upper());
  }
  return out(which == 0 ? acc_lo : acc_hi);
}

extern "C" double b_fast_mul(int32_t n, int32_t which) {
  protected_iv::traits_type::rounding rnd;
  double h = 2.0 / (double)n;
  uint64_t acc_lo = 0, acc_hi = 0;
  fast y(0.75, 1.25);
  for (int32_t k = 0; k < n; k++) {
    double a = (double)k * h;
    fast x(a, a + h);
    fast r = x * y;
    acc_lo = mix(acc_lo, r.lower());
    acc_hi = mix(acc_hi, r.upper());
  }
  return out(which == 0 ? acc_lo : acc_hi);
}

extern "C" double b_fast_div(int32_t n, int32_t which) {
  protected_iv::traits_type::rounding rnd;
  double h = 2.0 / (double)n;
  uint64_t acc_lo = 0, acc_hi = 0;
  fast y(0.75, 1.25);
  for (int32_t k = 0; k < n; k++) {
    double a = (double)k * h;
    fast x(a, a + h);
    fast r = x / y;
    acc_lo = mix(acc_lo, r.lower());
    acc_hi = mix(acc_hi, r.upper());
  }
  return out(which == 0 ? acc_lo : acc_hi);
}

extern "C" double b_fast_sqrt(int32_t n, int32_t which) {
  protected_iv::traits_type::rounding rnd;
  double h = 2.0 / (double)n;
  uint64_t acc_lo = 0, acc_hi = 0;
  fast y(0.75, 1.25);
  for (int32_t k = 0; k < n; k++) {
    double a = (double)k * h;
    fast x(a, a + h);
    fast r = sqrt(x);
    acc_lo = mix(acc_lo, r.lower());
    acc_hi = mix(acc_hi, r.upper());
  }
  return out(which == 0 ? acc_lo : acc_hi);
}
