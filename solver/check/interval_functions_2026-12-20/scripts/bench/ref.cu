// CUDA's double functions on the same points: not intervals, for scale only.
#define K(f) extern "C" __global__ void kc_##f(const double *L, double *Out, int n) { \
    int i = blockIdx.x * 256 + threadIdx.x; \
    if (i < n) { double v = f(L[i]); Out[2 * i] = v; Out[2 * i + 1] = v; } }
K(sin) K(cos) K(tan) K(log) K(exp)
