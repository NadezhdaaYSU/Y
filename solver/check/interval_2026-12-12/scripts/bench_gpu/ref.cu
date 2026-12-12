// Hand-written CUDA C references for the GPU interval benchmark
// (solver/check/interval_2026-12-12/). Both use CUDA's directed-rounding
// intrinsics (__dmul_rd, __dadd_ru, ...), which nvcc never contracts, and
// leave out what Y's intervals carry and these do not: NaI, the empty set,
// 0 times an infinity, and making -0 ends +0.
#define C8 {-0.75, 1.25, -0.375, 2.0, -1.5, 0.625, -0.25, 3.0}

// Y's way: all eight rounded end products, then min and max.
extern "C" __global__ void ref_iv(const double* L, const double* H, double* Out, int N) {
    int i = blockIdx.x * 256 + threadIdx.x;
    if (i >= N) return;
    const double c[8] = C8;
    double xl = L[i], xh = H[i], pl = 0.5, ph = 0.5;
#pragma unroll
    for (int k = 0; k < 8; k++) {
        double lo = fmin(fmin(__dmul_rd(pl, xl), __dmul_rd(pl, xh)), fmin(__dmul_rd(ph, xl), __dmul_rd(ph, xh)));
        double hi = fmax(fmax(__dmul_ru(pl, xl), __dmul_ru(pl, xh)), fmax(__dmul_ru(ph, xl), __dmul_ru(ph, xh)));
        pl = __dadd_rd(lo, c[k]);
        ph = __dadd_ru(hi, c[k]);
    }
    Out[2 * i] = pl;
    Out[2 * i + 1] = ph;
}

// Boost.Interval's way: two products chosen by the signs of the ends.
__device__ void mul_sign(double xl, double xh, double yl, double yh, double* rl, double* rh) {
    double lo, hi;
    if (xl < 0) {
        if (xh > 0) {
            if (yl < 0) {
                if (yh > 0) { lo = fmin(__dmul_rd(xl, yh), __dmul_rd(xh, yl)); hi = fmax(__dmul_ru(xl, yl), __dmul_ru(xh, yh)); }
                else { lo = __dmul_rd(xh, yl); hi = __dmul_ru(xl, yl); }
            } else {
                if (yh > 0) { lo = __dmul_rd(xl, yh); hi = __dmul_ru(xh, yh); }
                else { lo = 0; hi = 0; }
            }
        } else {
            if (yl < 0) {
                if (yh > 0) { lo = __dmul_rd(xl, yh); hi = __dmul_ru(xl, yl); }
                else { lo = __dmul_rd(xh, yh); hi = __dmul_ru(xl, yl); }
            } else {
                if (yh > 0) { lo = __dmul_rd(xl, yh); hi = __dmul_ru(xh, yl); }
                else { lo = 0; hi = 0; }
            }
        }
    } else {
        if (xh > 0) {
            if (yl < 0) {
                if (yh > 0) { lo = __dmul_rd(xh, yl); hi = __dmul_ru(xh, yh); }
                else { lo = __dmul_rd(xh, yl); hi = __dmul_ru(xl, yh); }
            } else {
                if (yh > 0) { lo = __dmul_rd(xl, yl); hi = __dmul_ru(xh, yh); }
                else { lo = 0; hi = 0; }
            }
        } else { lo = 0; hi = 0; }
    }
    *rl = lo;
    *rh = hi;
}

extern "C" __global__ void ref_iv_sign(const double* L, const double* H, double* Out, int N) {
    int i = blockIdx.x * 256 + threadIdx.x;
    if (i >= N) return;
    const double c[8] = C8;
    double xl = L[i], xh = H[i], pl = 0.5, ph = 0.5;
#pragma unroll
    for (int k = 0; k < 8; k++) {
        double lo, hi;
        mul_sign(pl, ph, xl, xh, &lo, &hi);
        pl = __dadd_rd(lo, c[k]);
        ph = __dadd_ru(hi, c[k]);
    }
    Out[2 * i] = pl;
    Out[2 * i + 1] = ph;
}

// Plain F64, contracted to fma as Y's F64 kernel is.
extern "C" __global__ void ref_f64(const double* L, const double* H, double* Out, int N) {
    int i = blockIdx.x * 256 + threadIdx.x;
    if (i >= N) return;
    const double c[8] = C8;
    double x = L[i], p = 0.5;
#pragma unroll
    for (int k = 0; k < 8; k++) p = fma(p, x, c[k]);
    Out[2 * i] = p;
    Out[2 * i + 1] = p;
}
