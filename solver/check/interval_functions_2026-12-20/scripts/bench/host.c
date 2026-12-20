// The GPU interval-function benchmark host (record
// solver/check/interval_functions_2026-12-20/).
// host <Y cubin> <CUDA cubin> <rounds> <log2 n>
//
// For each function: Y's kernel ky_f and CUDA C's kc_f on L[i] = base + i *
// (width / n). The check: every Y GPU interval has the same bits as Y's CPU
// code (y_f_end, linked in from the LLVM backend), and how often CUDA's double
// lies outside it is counted (for information). Then <rounds> rounds, each
// launching every kernel LAUNCHES times between two events, in an order
// shuffled per round; one CSV line per measurement.
#include <cuda.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define CK(x) do { CUresult r_ = (x); if (r_ != CUDA_SUCCESS) { const char *s_; cuGetErrorString(r_, &s_); \
    fprintf(stderr, "%s:%d %s: %s\n", __FILE__, __LINE__, #x, s_); exit(2); } } while (0)
#define LAUNCHES 10
#define NF 5
double y_sin_end(double, int32_t); double y_cos_end(double, int32_t); double y_tan_end(double, int32_t);
double y_log_end(double, int32_t); double y_exp_end(double, int32_t);
static const char *names[NF] = {"sin", "cos", "tan", "log", "exp"};
static const double base[NF] = {-4.0, -4.0, -4.0, 0.0625, -16.0}, width[NF] = {8.0, 8.0, 8.0, 8.0, 32.0};
static double (*yend[NF])(double, int32_t) = {y_sin_end, y_cos_end, y_tan_end, y_log_end, y_exp_end};
static uint64_t bits(double x) { uint64_t b; memcpy(&b, &x, 8); return b; }
static uint64_t rng = 20261220;
static uint64_t next(void) { rng ^= rng << 13; rng ^= rng >> 7; rng ^= rng << 17; return rng; }

int main(int argc, char **argv) {
    if (argc != 5) { fprintf(stderr, "usage: host ycubin refcubin rounds log2n\n"); return 2; }
    int rounds = atoi(argv[3]), lg = atoi(argv[4]);
    int n = 1 << lg;
    CK(cuInit(0));
    CUdevice dev; CK(cuDeviceGet(&dev, 0));
    char dname[256]; CK(cuDeviceGetName(dname, sizeof dname, dev));
    int drv; CK(cuDriverGetVersion(&drv));
    printf("device %s, driver API %d\n", dname, drv);
    CUcontext ctx; CK(cuDevicePrimaryCtxRetain(&ctx, dev)); CK(cuCtxSetCurrent(ctx));
    CUmodule ym, rm; CK(cuModuleLoad(&ym, argv[1])); CK(cuModuleLoad(&rm, argv[2]));
    CUfunction fy[NF], fc[NF];
    double *L[NF], *out = malloc(16 * (size_t)n);
    CUdeviceptr dL[NF], dO; CK(cuMemAlloc(&dO, 16 * (size_t)n));
    void *args[NF][3];
    unsigned blocks = (unsigned)((n + 255) / 256);
    int bad = 0;
    for (int f = 0; f < NF; f++) {
        char nm[32];
        snprintf(nm, sizeof nm, "ky_%s", names[f]); CK(cuModuleGetFunction(&fy[f], ym, nm));
        snprintf(nm, sizeof nm, "kc_%s", names[f]); CK(cuModuleGetFunction(&fc[f], rm, nm));
        L[f] = malloc(8 * (size_t)n);
        double h = width[f] / n;
        for (int k = 0; k < n; k++) L[f][k] = (double)k * h + base[f];
        CK(cuMemAlloc(&dL[f], 8 * (size_t)n)); CK(cuMemcpyHtoD(dL[f], L[f], 8 * (size_t)n));
        args[f][0] = &dL[f]; args[f][1] = &dO; args[f][2] = &n;
        // Y on the GPU against Y on the CPU, bit for bit.
        CK(cuMemsetD8(dO, 0xAB, 16 * (size_t)n));
        CK(cuLaunchKernel(fy[f], blocks, 1, 1, 256, 1, 1, 0, 0, args[f], 0));
        CK(cuCtxSynchronize());
        CK(cuMemcpyDtoH(out, dO, 16 * (size_t)n));
        long differ = 0, cuda_out = 0;
        double *y = malloc(16 * (size_t)n);
        memcpy(y, out, 16 * (size_t)n);
        for (int k = 0; k < n; k++) {
            if (bits(y[2 * k]) != bits(yend[f](L[f][k], 0)) || bits(y[2 * k + 1]) != bits(yend[f](L[f][k], 1))) differ++;
        }
        CK(cuLaunchKernel(fc[f], blocks, 1, 1, 256, 1, 1, 0, 0, args[f], 0));
        CK(cuCtxSynchronize());
        CK(cuMemcpyDtoH(out, dO, 16 * (size_t)n));
        for (int k = 0; k < n; k++) if (!(y[2 * k] <= out[2 * k] && out[2 * k] <= y[2 * k + 1])) cuda_out++;
        free(y);
        printf("check,%s,%d,gpu_differs_from_cpu=%ld,cuda_double_outside_y=%ld\n", names[f], n, differ, cuda_out);
        if (differ) bad++;
    }
    if (bad) { fprintf(stderr, "GPU results differ from the CPU's: not timed\n"); return 1; }
    CUevent e0, e1; CK(cuEventCreate(&e0, 0)); CK(cuEventCreate(&e1, 0));
    for (int f = 0; f < NF; f++)
        for (int r = 0; r < 3; r++) {
            CK(cuLaunchKernel(fy[f], blocks, 1, 1, 256, 1, 1, 0, 0, args[f], 0));
            CK(cuLaunchKernel(fc[f], blocks, 1, 1, 256, 1, 1, 0, 0, args[f], 0));
        }
    CK(cuCtxSynchronize());
    printf("round,position,work,variant,n,launches,ms,ns_per_element\n");
    for (int r = 0; r < rounds; r++) {
        int order[2 * NF];
        for (int v = 0; v < 2 * NF; v++) order[v] = v;
        for (int v = 2 * NF - 1; v > 0; v--) { int j = (int)(next() % (uint64_t)(v + 1)); int t = order[v]; order[v] = order[j]; order[j] = t; }
        for (int pos = 0; pos < 2 * NF; pos++) {
            int f = order[pos] / 2, which = order[pos] % 2;
            CUfunction g = which == 0 ? fy[f] : fc[f];
            CK(cuEventRecord(e0, 0));
            for (int l = 0; l < LAUNCHES; l++) CK(cuLaunchKernel(g, blocks, 1, 1, 256, 1, 1, 0, 0, args[f], 0));
            CK(cuEventRecord(e1, 0));
            CK(cuEventSynchronize(e1));
            float ms; CK(cuEventElapsedTime(&ms, e0, e1));
            printf("%d,%d,%s,%s,%d,%d,%.6f,%.6f\n", r, pos, names[f], which == 0 ? "y_interval" : "cuda_double", n, LAUNCHES,
                   ms, ms * 1e6 / ((double)LAUNCHES * n));
        }
    }
    return 0;
}
