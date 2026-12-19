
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
    R (*init)(unsigned) = (R (*)(unsigned))dlsym(h, "cuInit");
    R (*dev)(int *, int) = (R (*)(int *, int))dlsym(h, "cuDeviceGet");
    R (*ctx)(void **, unsigned, int) = (R (*)(void **, unsigned, int))dlsym(h, "cuCtxCreate_v2");
    R (*load)(void **, const void *) = (R (*)(void **, const void *))dlsym(h, "cuModuleLoadData");
    R (*getf)(void **, void *, const char *) = (R (*)(void **, void *, const char *))dlsym(h, "cuModuleGetFunction");
    R (*launch)(void *, unsigned, unsigned, unsigned, unsigned, unsigned, unsigned, unsigned, void *, void **, void **) =
        (R (*)(void *, unsigned, unsigned, unsigned, unsigned, unsigned, unsigned, unsigned, void *, void **, void **))dlsym(h, "cuLaunchKernel");
    R (*sync)(void) = (R (*)(void))dlsym(h, "cuCtxSynchronize");
    R (*alloc)(U *, size_t) = (R (*)(U *, size_t))dlsym(h, "cuMemAlloc_v2");
    R (*htod)(U, const void *, size_t) = (R (*)(U, const void *, size_t))dlsym(h, "cuMemcpyHtoD_v2");
    R (*dtoh)(void *, U, size_t) = (R (*)(void *, U, size_t))dlsym(h, "cuMemcpyDtoH_v2");
    R (*memset8)(U, unsigned char, size_t) = (R (*)(U, unsigned char, size_t))dlsym(h, "cuMemsetD8_v2");
    if (!init || !dev || !ctx || !load || !getf || !launch || !sync || !alloc || !htod || !dtoh || !memset8) return 5;
    int d; void *c, *m, *f;
    if (init(0) || dev(&d, 0)) return 5;
    if (ctx(&c, 0, d)) return 5;
    FILE *in = fopen(argv[1], "rb");
    if (!in) return 2;
    fseek(in, 0, SEEK_END); long n = ftell(in); fseek(in, 0, SEEK_SET);
    char *text = calloc(n + 1, 1);
    if (fread(text, 1, n, in) != (size_t)n) return 2;
    fclose(in);
    R r = load(&m, text);
    if (r) { fprintf(stderr, "load %d\n", r); return 4; }
    if ((r = getf(&f, m, argv[2]))) { fprintf(stderr, "function %d\n", r); return 4; }
    unsigned g[3], b[3];
    for (int i = 0; i < 3; i++) { g[i] = (unsigned)strtoul(argv[3 + i], 0, 10); b[i] = (unsigned)strtoul(argv[6 + i], 0, 10); }
    U vals[64]; U sizes[64]; void *ptrs[64]; const char *outs[64];
    int np = 0;
    for (int i = 9; i < argc; i++) {
        char *a = argv[i];
        if (!strncmp(a, "o:", 2)) { if (np == 0) return 2; outs[np - 1] = a + 2; continue; }
        if (np == 64) return 2;
        outs[np] = 0; sizes[np] = 0;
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
        } else if (!strncmp(a, "a:", 2)) {
            int k; U off;
            if (sscanf(a + 2, "%d:%llu", &k, &off) != 2 || k < 0 || k >= np) return 2;
            vals[np] = vals[k] + off;
        } else if (!strncmp(a, "s:", 2)) {
            vals[np] = (U)strtoll(a + 2, 0, 10);
        } else return 2;
        ptrs[np] = &vals[np];
        np++;
    }
    if ((r = launch(f, g[0], g[1], g[2], b[0], b[1], b[2], 0, 0, ptrs, 0))) { fprintf(stderr, "launch %d\n", r); return 4; }
    r = sync();
    fflush(stdout);
    if (r == 710) { fprintf(stderr, "CUDA_ERROR_ASSERT\n"); return 3; }
    if (r) { fprintf(stderr, "sync %d\n", r); return 4; }
    for (int i = 0; i < np; i++) {
        if (!outs[i]) continue;
        char *bytes = malloc(sizes[i] ? sizes[i] : 1);
        if (sizes[i] && dtoh(bytes, vals[i], sizes[i])) return 4;
        FILE *o = fopen(outs[i], "wb");
        if (!o || fwrite(bytes, 1, sizes[i], o) != sizes[i]) return 2;
        fclose(o);
    }
    return 0;
}
