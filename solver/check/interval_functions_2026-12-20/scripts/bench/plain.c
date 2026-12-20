// libm's double functions on the same points: not intervals (each value may
// be off by an ulp and says nothing about it), timed for scale only.
#include <math.h>
#include <stdint.h>
#include <string.h>
static inline uint64_t mix(uint64_t a, double x) { uint64_t b; memcpy(&b, &x, 8); return ((a << 1) | (a >> 63)) ^ b; }
static inline double out(uint64_t a) { double d; memcpy(&d, &a, 8); return d; }
#define C(f, base, width) \
  double c_##f(int32_t n, int32_t which) { \
    (void)which; double h = width / (double)n; uint64_t acc = 0; \
    for (int32_t k = 0; k < n; k++) acc = mix(acc, f((double)k * h + base)); \
    return out(acc); }
C(sin, -4.0, 8.0) C(cos, -4.0, 8.0) C(tan, -4.0, 8.0) C(log, 0.0625, 8.0) C(exp, -16.0, 32.0)
