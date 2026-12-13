// Plain double: compiled with -ffp-contract=off, as Y computes F64 (fmul then fadd).

#include <math.h>
#include <stdint.h>

double c_poly_f64(int32_t n, int32_t which) {
  (void)which;
  double h = 2.0 / (double)n, acc = 0.0, p;
  for (int32_t k = 0; k < n; k++) {
    double x = (double)k * h - 1.0;
    p = 0.5;
    p = p * x + -0.75;
    p = p * x + 1.25;
    p = p * x + -0.375;
    p = p * x + 2.0;
    p = p * x + -1.5;
    p = p * x + 0.625;
    p = p * x + -0.25;
    p = p * x + 3.0;
    acc = acc + p;
  }
  return acc;
}

double c_add_f64(int32_t n, int32_t which) {
  (void)which;
  double h = 2.0 / (double)n, acc = 0.0;
  for (int32_t k = 0; k < n; k++) {
    double x = (double)k * h;
    acc = acc + x + 1.25;
  }
  return acc;
}

double c_mul_f64(int32_t n, int32_t which) {
  (void)which;
  double h = 2.0 / (double)n, acc = 0.0;
  for (int32_t k = 0; k < n; k++) {
    double x = (double)k * h;
    acc = acc + x * 1.25;
  }
  return acc;
}

double c_div_f64(int32_t n, int32_t which) {
  (void)which;
  double h = 2.0 / (double)n, acc = 0.0;
  for (int32_t k = 0; k < n; k++) {
    double x = (double)k * h;
    acc = acc + x / 1.25;
  }
  return acc;
}

double c_sqrt_f64(int32_t n, int32_t which) {
  (void)which;
  double h = 2.0 / (double)n, acc = 0.0;
  for (int32_t k = 0; k < n; k++) {
    double x = (double)k * h;
    acc = acc + sqrt(x);
  }
  return acc;
}
