// GPU interval benchmark host (solver/check/interval_2026-12-12/).
// host <Y cubin> <reference cubin> <rounds> <log2 n> <seed>
//
// Loads Y's poly_iv and poly_f64 and the CUDA C ref_iv, ref_iv_sign and
// ref_f64; checks first that the three interval kernels give the same bits
// for every element and that each F64 kernel matches the same fma chain run
// on the CPU; then runs <rounds> rounds, each launching every kernel LAUNCHES
// times between two events, in an order shuffled per round. Prints the
// checks, a rotate-xor checksum of Y's interval ends (to compare with the
// CPU), and one CSV line per measurement.
#include <cuda.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define CK(x) do { CUresult r_ = (x); if (r_ != CUDA_SUCCESS) { const char *s_; cuGetErrorString(r_, &s_); \
    fprintf(stderr, "%s:%d %s: %s\n", __FILE__, __LINE__, #x, s_); exit(2); } } while (0)
#define LAUNCHES 10
#define NV 5

static const char *names[NV] = {"y_iv", "y_f64", "cuda_iv8", "cuda_iv_sign", "cuda_f64"};

static uint64_t bits(double x) { uint64_t b; memcpy(&b, &x, 8); return b; }
static uint64_t rng = 1;
static uint64_t next(void) { rng ^= rng << 13; rng ^= rng >> 7; rng ^= rng << 17; return rng; }

int main(int argc, char **argv) {
    if (argc != 6) { fprintf(stderr, "usage: host ycubin refcubin rounds log2n seed\n"); return 2; }
    int rounds = atoi(argv[3]), lg = atoi(argv[4]);
    rng = strtoull(argv[5], 0, 10);
    int n = 1 << lg;
    CK(cuInit(0));
    CUdevice dev; CK(cuDeviceGet(&dev, 0));
    char dname[256]; CK(cuDeviceGetName(dname, sizeof dname, dev));
    int drv; CK(cuDriverGetVersion(&drv));
    printf("device %s, driver API %d\n", dname, drv);
    CUcontext ctx; CK(cuDevicePrimaryCtxRetain(&ctx, dev)); CK(cuCtxSetCurrent(ctx));
    CUmodule ym, rm; CK(cuModuleLoad(&ym, argv[1])); CK(cuModuleLoad(&rm, argv[2]));
    CUfunction f[NV];
    CK(cuModuleGetFunction(&f[0], ym, "poly_iv"));
    CK(cuModuleGetFunction(&f[1], ym, "poly_f64"));
    CK(cuModuleGetFunction(&f[2], rm, "ref_iv"));
    CK(cuModuleGetFunction(&f[3], rm, "ref_iv_sign"));
    CK(cuModuleGetFunction(&f[4], rm, "ref_f64"));

    // [L[k], H[k]] = [k h - 1, k h - 1 + h], h = 2 / n: exact for n a power of two.
    double h = 2.0 / n;
    double *L = malloc(8 * (size_t)n), *H = malloc(8 * (size_t)n);
    for (int k = 0; k < n; k++) { L[k] = k * h - 1.0; H[k] = L[k] + h; }
    CUdeviceptr dL, dH, dO[NV];
    CK(cuMemAlloc(&dL, 8 * (size_t)n)); CK(cuMemAlloc(&dH, 8 * (size_t)n));
    CK(cuMemcpyHtoD(dL, L, 8 * (size_t)n)); CK(cuMemcpyHtoD(dH, H, 8 * (size_t)n));
    double *out[NV];
    for (int v = 0; v < NV; v++) { CK(cuMemAlloc(&dO[v], 16 * (size_t)n)); out[v] = malloc(16 * (size_t)n); }
    unsigned blocks = (unsigned)((n + 255) / 256);
    void *args[NV][4];
    for (int v = 0; v < NV; v++) { args[v][0] = &dL; args[v][1] = &dH; args[v][2] = &dO[v]; args[v][3] = &n; }

    // Checks.
    for (int v = 0; v < NV; v++) {
        CK(cuMemsetD8(dO[v], 0xAB, 16 * (size_t)n));
        CK(cuLaunchKernel(f[v], blocks, 1, 1, 256, 1, 1, 0, 0, args[v], 0));
        CK(cuCtxSynchronize());
        CK(cuMemcpyDtoH(out[v], dO[v], 16 * (size_t)n));
    }
    const double c[8] = {-0.75, 1.25, -0.375, 2.0, -1.5, 0.625, -0.25, 3.0};
    long diff[NV] = {0};
    for (int k = 0; k < n; k++) {
        double p = 0.5;
        for (int j = 0; j < 8; j++) p = fma(p, L[k], c[j]);
        for (int e = 0; e < 2; e++) {
            uint64_t yi = bits(out[0][2 * k + e]);
            if (bits(out[2][2 * k + e]) != yi) diff[2]++;
            if (bits(out[3][2 * k + e]) != yi) diff[3]++;
            if (bits(out[1][2 * k + e]) != bits(p)) diff[1]++;
            if (bits(out[4][2 * k + e]) != bits(p)) diff[4]++;
        }
        // The F64 value at L[k] lies inside Y's interval over [L[k], H[k]].
        if (!(out[0][2 * k] <= p && p <= out[0][2 * k + 1])) diff[0]++;
    }
    printf("check: y_iv ends differing from cuda_iv8 %ld, from cuda_iv_sign %ld; F64 results differing from the CPU's fma chain: y_f64 %ld, cuda_f64 %ld; points outside y_iv %ld\n",
           diff[2], diff[3], diff[1], diff[4], diff[0]);
    uint64_t alo = 0, ahi = 0;
    for (int k = 0; k < n; k++) {
        alo = ((alo << 1) | (alo >> 63)) ^ bits(out[0][2 * k]);
        ahi = ((ahi << 1) | (ahi >> 63)) ^ bits(out[0][2 * k + 1]);
    }
    printf("checksum y_iv lo %016llx hi %016llx\n", (unsigned long long)alo, (unsigned long long)ahi);
    // The point count is not a gate: the fma chain rounds, so its value is
    // not the exact one the interval must hold.
    if (diff[1] || diff[2] || diff[3] || diff[4]) { fprintf(stderr, "results differ: not timed\n"); return 1; }

    CUevent e0, e1; CK(cuEventCreate(&e0, 0)); CK(cuEventCreate(&e1, 0));
    // Warm-up.
    for (int v = 0; v < NV; v++)
        for (int r = 0; r < 3; r++) CK(cuLaunchKernel(f[v], blocks, 1, 1, 256, 1, 1, 0, 0, args[v], 0));
    CK(cuCtxSynchronize());
    printf("round,position,variant,n,launches,ms,ns_per_element\n");
    for (int r = 0; r < rounds; r++) {
        int order[NV];
        for (int v = 0; v < NV; v++) order[v] = v;
        for (int v = NV - 1; v > 0; v--) { int j = (int)(next() % (uint64_t)(v + 1)); int t = order[v]; order[v] = order[j]; order[j] = t; }
        for (int pos = 0; pos < NV; pos++) {
            int v = order[pos];
            CK(cuEventRecord(e0, 0));
            for (int l = 0; l < LAUNCHES; l++) CK(cuLaunchKernel(f[v], blocks, 1, 1, 256, 1, 1, 0, 0, args[v], 0));
            CK(cuEventRecord(e1, 0));
            CK(cuEventSynchronize(e1));
            float ms; CK(cuEventElapsedTime(&ms, e0, e1));
            printf("%d,%d,%s,%d,%d,%.6f,%.6f\n", r, pos, names[v], n, LAUNCHES, ms, ms * 1e6 / ((double)LAUNCHES * n));
        }
    }
    return 0;
}
