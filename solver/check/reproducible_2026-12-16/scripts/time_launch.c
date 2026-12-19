// time_launch ROUNDS REPS GRID BLOCK PTX_A KERNEL_A PTX_B KERNEL_B ARG...
//
// Times two kernels with the same parameters, interleaved in one process:
// each round launches A REPS times between two CUDA events, then B, and
// prints "round R a_us b_us" (microseconds per launch). ARG is as in the
// test launcher: z:BYTES (zeros), f:FILE (a file's bytes), s:VALUE (a
// scalar, passed in 8 bytes). After the last round it copies each buffer
// back after one more launch of A, then of B, and prints a hash of the
// bytes after each, so a run that computed nothing shows. Exit 0, or 3 if
// a launch stopped (CUDA_ERROR_ASSERT), 4 on another CUDA error.
#include <dlfcn.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
typedef int R;
typedef unsigned long long U;
int main(int argc, char **argv) {
    if (argc < 9) return 2;
    void *h = dlopen("libcuda.so.1", RTLD_NOW);
    if (!h) return 5;
    R (*init)(unsigned) = dlsym(h, "cuInit");
    R (*dev)(int *, int) = dlsym(h, "cuDeviceGet");
    R (*ctx)(void **, unsigned, int) = dlsym(h, "cuCtxCreate_v2");
    R (*load)(void **, const void *) = dlsym(h, "cuModuleLoadData");
    R (*getf)(void **, void *, const char *) = dlsym(h, "cuModuleGetFunction");
    R (*launch)(void *, unsigned, unsigned, unsigned, unsigned, unsigned, unsigned, unsigned, void *, void **, void **) =
        dlsym(h, "cuLaunchKernel");
    R (*sync)(void) = dlsym(h, "cuCtxSynchronize");
    R (*alloc)(U *, size_t) = dlsym(h, "cuMemAlloc_v2");
    R (*htod)(U, const void *, size_t) = dlsym(h, "cuMemcpyHtoD_v2");
    R (*dtoh)(void *, U, size_t) = dlsym(h, "cuMemcpyDtoH_v2");
    R (*memset8)(U, unsigned char, size_t) = dlsym(h, "cuMemsetD8_v2");
    R (*evc)(void **, unsigned) = dlsym(h, "cuEventCreate");
    R (*evr)(void *, void *) = dlsym(h, "cuEventRecord");
    R (*evs)(void *) = dlsym(h, "cuEventSynchronize");
    R (*eve)(float *, void *, void *) = dlsym(h, "cuEventElapsedTime_v2");
    if (!eve) eve = dlsym(h, "cuEventElapsedTime");
    if (!init || !dev || !ctx || !load || !getf || !launch || !sync || !alloc || !htod || !dtoh || !memset8 || !evc || !evr || !evs || !eve)
        return 5;
    int rounds = atoi(argv[1]), reps = atoi(argv[2]);
    unsigned grid = (unsigned)strtoul(argv[3], 0, 10), block = (unsigned)strtoul(argv[4], 0, 10);
    int d; void *c, *mod[2], *fn[2];
    if (init(0) || dev(&d, 0) || ctx(&c, 0, d)) return 5;
    for (int k = 0; k < 2; k++) {
        FILE *in = fopen(argv[5 + 2 * k], "rb");
        if (!in) return 2;
        fseek(in, 0, SEEK_END); long n = ftell(in); fseek(in, 0, SEEK_SET);
        char *text = calloc(n + 1, 1);
        if (fread(text, 1, n, in) != (size_t)n) return 2;
        fclose(in);
        R r = load(&mod[k], text);
        if (r) { fprintf(stderr, "load %d\n", r); return 4; }
        if ((r = getf(&fn[k], mod[k], argv[6 + 2 * k]))) { fprintf(stderr, "function %d\n", r); return 4; }
    }
    U vals[64], sizes[64]; void *ptrs[64]; int np = 0;
    for (int i = 9; i < argc; i++) {
        char *a = argv[i];
        if (np == 64) return 2;
        sizes[np] = 0;
        if (!strncmp(a, "z:", 2)) {
            U bytes = strtoull(a + 2, 0, 10);
            if (alloc(&vals[np], bytes ? bytes : 1)) return 4;
            if (bytes && memset8(vals[np], 0, bytes)) return 4;
            sizes[np] = bytes;
        } else if (!strncmp(a, "f:", 2)) {
            FILE *fi = fopen(a + 2, "rb");
            if (!fi) return 2;
            fseek(fi, 0, SEEK_END); long len = ftell(fi); fseek(fi, 0, SEEK_SET);
            char *bytes = malloc(len ? len : 1);
            if (fread(bytes, 1, len, fi) != (size_t)len) return 2;
            fclose(fi);
            if (alloc(&vals[np], len ? len : 1)) return 4;
            if (len && htod(vals[np], bytes, len)) return 4;
            sizes[np] = len;
        } else if (!strncmp(a, "s:", 2)) {
            vals[np] = (U)strtoll(a + 2, 0, 10);
        } else return 2;
        ptrs[np] = &vals[np];
        np++;
    }
    void *e0, *e1;
    if (evc(&e0, 0) || evc(&e1, 0)) return 4;
    // One launch of each first: loads the modules onto the GPU.
    for (int k = 0; k < 2; k++) {
        if (launch(fn[k], grid, 1, 1, block, 1, 1, 0, 0, ptrs, 0)) return 4;
        R r = sync();
        if (r == 710) return 3;
        if (r) { fprintf(stderr, "sync %d\n", r); return 4; }
    }
    for (int round = 0; round < rounds; round++) {
        float ms[2];
        for (int k = 0; k < 2; k++) {
            evr(e0, 0);
            for (int j = 0; j < reps; j++)
                if (launch(fn[k], grid, 1, 1, block, 1, 1, 0, 0, ptrs, 0)) return 4;
            evr(e1, 0);
            R r = evs(e1);
            if (r == 710) return 3;
            if (r) { fprintf(stderr, "event %d\n", r); return 4; }
            if (eve(&ms[k], e0, e1)) return 4;
        }
        printf("round %d %.3f %.3f\n", round, 1000.0 * ms[0] / reps, 1000.0 * ms[1] / reps);
    }
    for (int k = 0; k < 2; k++) {
        if (launch(fn[k], grid, 1, 1, block, 1, 1, 0, 0, ptrs, 0)) return 4;
        if (sync()) return 4;
        U sum = 0;
        for (int i = 0; i < np; i++) {
            if (!sizes[i]) continue;
            unsigned char *b = malloc(sizes[i]);
            if (dtoh(b, vals[i], sizes[i])) return 4;
            for (U j = 0; j < sizes[i]; j++) sum = sum * 31 + b[j];
            free(b);
        }
        printf("bytes %c %llu\n", k ? 'b' : 'a', sum);
    }
    return 0;
}
