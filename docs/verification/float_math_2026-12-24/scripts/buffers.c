// Inputs for the GPU, and the check of what came back.
// usage: buffers write N     writes FUNCTION.x, .y, .z (arguments)
//        buffers check N     reads FUNCTION.gpu too; compares Y on the CPU
//                            and on the GPU with each other, and both with
//                            MPFR for sqrt and fma
#include "common.h"
double y_exp(double), y_log(double), y_sin(double), y_cos(double), y_pow(double, double), y_sqrt(double),
    y_fma(double, double, double);
float y_powf(float, float), y_fmaf(float, float, float);
static const char *F[] = {"exp", "log", "sin", "cos", "pow", "sqrt", "fma", "powf", "fmaf"};
static const double S[] = {0.0, -0.0, INFINITY, -INFINITY, NAN, -NAN, 1, -1, 2, -2, 0.5, -0.5, 3, -3, 0x1p-1074, -0x1p-1074,
    0x1p-1022, 0x1.fffffffffffffp1023, -0x1.fffffffffffffp1023, 709.782712893384, 709.7827128933841, -745.1332191019411,
    -745.1332191019412, 3.141592653589793, 1.5707963267948966, 1e22, 0x1p-54, -0x1p-54, 0x1p-27, 1e300, -1075, 1075};
enum { NS = sizeof S / sizeof *S };
static void *file(const char *f, const char *part, const char *mode, void *p, size_t bytes) {
    char name[32];
    sprintf(name, "%s.%s", f, part);
    FILE *h = fopen(name, mode);
    if (!p) p = malloc(bytes);
    if (!h || (*mode == 'w' ? fwrite(p, 1, bytes, h) : fread(p, 1, bytes, h)) != bytes) { perror(name); exit(2); }
    fclose(h);
    return p;
}
static void arguments(int k, size_t i, double *a, double *b, double *c) {
    int q = r64() % 6;
    if (k < 4 && i < NS) { *a = S[i]; return; }
    if ((k == 4 || k >= 6) && i < NS * NS) { *a = S[i / NS]; *b = S[i % NS]; *c = S[(i * 7) % NS]; return; }
    if (k == 0) *a = q < 3 ? u01() * 1460 - 748 : q == 3 ? expo(-60, 9) : q == 4 ? fb(r64()) : few();
    else if (k == 1)
        *a = q < 3    ? fabs(fb(r64()))
             : q == 3 ? 1 + ldexp(u01() - 0.5, -(int)(r64() % 50))
             : q == 4 ? fb(0x3ff0000000000000ull + (int64_t)(r64() % 200001) - 100000)
                      : u01() * 4;
    else if (k < 4) *a = q < 2 ? expo(-30, 3) : q == 2 ? expo(-30, 1023) : q == 3 ? expo(0, 60) : q == 4 ? few() : fb(r64());
    else if (k == 4 || k == 7) {
        double top = k == 4 ? 2200 : 290, low = k == 4 ? 1100 : 150;
        *a = q == 0 ? fabs(k == 4 ? expo(-1022, 1023) : expo(-126, 127)) : q == 1 ? 1 + ldexp(u01() - 0.5, -(int)(r64() % (k == 4 ? 50 : 20)))
             : q == 2 ? (double)(1 + r64() % 2000) : q == 3 ? (double)(1 + r64() % 20000) * 0.25 : q == 4 ? expo(-4, 4) : fb(r64());
        *b = q < 2 ? (u01() * top - low) / log2(*a) : q == 2 ? (double)((int)(r64() % 80) - 10)
             : q == 3 ? ldexp((double)((int)(r64() % 64) - 8), -(int)(r64() % 6)) : q == 4 ? (double)((int)(r64() % 200) - 100) : fb(r64());
    } else if (k == 5) *a = q < 4 ? fabs(fb(r64())) : q == 4 ? fb(r64() >> 12) : few();
    else {  // fma: any bits, products that c cancels nearly or partly, subnormal results
        int wide = k == 6 ? 100 : 20, tiny = k == 6 ? -600 : -70;
        *a = q == 0 ? fb(r64()) : q == 4 ? expo(tiny, tiny) : expo(-wide, wide);
        *b = q == 0 ? fb(r64()) : q == 4 ? expo(tiny, tiny + 60) : expo(-wide, wide);
        if (k == 8) { *a = (float)*a; *b = (float)*b; }
        double p = k == 8 ? (double)(float)(*a * *b) : *a * *b;
        *c = q == 0 ? fb(r64()) : q == 1 ? -p : q == 2 ? -p * (1 + (k == 6 ? 0x1p-52 : 0x1p-23)) : q == 3 ? ldexp(-p, (int)(r64() % 120) - 60)
             : q == 4 ? (k == 6 ? fb(r64() >> 12) : (double)fb32(r64() & 0x7fffff)) : p;
    }
}
int main(int argc, char **v) {
    size_t n = atol(v[2]);
    int write = !strcmp(v[1], "write"), wrong = 0;
    mpfr_t A, B, C, Z;
    mpfr_inits2(53, A, B, C, Z, (mpfr_ptr)0);
    for (int k = 0; k < 9; k++) {
        int narrow = k >= 7, args = k < 4 || k == 5 ? 1 : k == 4 || k == 7 ? 2 : 3;
        size_t size = narrow ? 4 : 8;
        const char *part[] = {"x", "y", "z"};
        if (write) {
            seed = 977 * (k + 1);
            char *p[3];
            for (int j = 0; j < 3; j++) p[j] = malloc(n * size);
            for (size_t i = 0; i < n; i++) {
                double x[3] = {0, 0, 0};
                arguments(k, i, x, x + 1, x + 2);
                for (int j = 0; j < 3; j++) {
                    if (narrow) ((float *)p[j])[i] = (float)x[j];
                    else ((double *)p[j])[i] = x[j];
                }
            }
            for (int j = 0; j < args; j++) file(F[k], part[j], "wb", p[j], n * size), free(p[j]);
            continue;
        }
        void *p[3] = {0, 0, 0}, *g = file(F[k], "gpu", "rb", 0, n * size);
        for (int j = 0; j < args; j++) p[j] = file(F[k], part[j], "rb", 0, n * size);
        int prec = narrow ? 24 : 53, mpfr = k >= 5;
        mpfr_set_emin(narrow ? -148 : -1073);
        mpfr_set_emax(narrow ? 128 : 1024);
        mpfr_set_prec(A, prec), mpfr_set_prec(B, prec), mpfr_set_prec(C, prec), mpfr_set_prec(Z, prec);
        size_t differ = 0, off = 0;
        for (size_t i = 0; i < n; i++) {
            u64 cpu, gpu, want;
            if (narrow) {
                float a = ((float *)p[0])[i], b = ((float *)p[1])[i], c = k == 8 ? ((float *)p[2])[i] : 0;
                cpu = bf32(k == 7 ? y_powf(a, b) : y_fmaf(a, b, c));
                gpu = ((u32 *)g)[i];
                mpfr_set_flt(A, a, MPFR_RNDN), mpfr_set_flt(B, b, MPFR_RNDN), mpfr_set_flt(C, c, MPFR_RNDN);
            } else {
                double a = ((double *)p[0])[i], b = args > 1 ? ((double *)p[1])[i] : 0, c = args > 2 ? ((double *)p[2])[i] : 0;
                cpu = bf(k == 0 ? y_exp(a) : k == 1 ? y_log(a) : k == 2 ? y_sin(a) : k == 3 ? y_cos(a) : k == 4 ? y_pow(a, b)
                         : k == 5 ? y_sqrt(a) : y_fma(a, b, c));
                gpu = ((u64 *)g)[i];
                if (mpfr) mpfr_set_d(A, a, MPFR_RNDN), mpfr_set_d(B, b, MPFR_RNDN), mpfr_set_d(C, c, MPFR_RNDN);
            }
            differ += cpu != gpu;
            if (!mpfr) continue;
            int t = k == 5 ? mpfr_sqrt(Z, A, MPFR_RNDN) : k == 7 ? mpfr_pow(Z, A, B, MPFR_RNDN) : mpfr_fma(Z, A, B, C, MPFR_RNDN);
            mpfr_subnormalize(Z, t, MPFR_RNDN);
            want = narrow ? (mpfr_nan_p(Z) ? 0x7fc00000u : bf32(mpfr_get_flt(Z, MPFR_RNDN)))
                          : (mpfr_nan_p(Z) ? 0x7ff8000000000000ull : bf(mpfr_get_d(Z, MPFR_RNDN)));
            if (cpu != want && off++ < 3) printf("BAD %s %zu: %llx, MPFR %llx\n", F[k], i, (unsigned long long)cpu, (unsigned long long)want);
        }
        printf("%s: %zu calls, %zu differ between the CPU and the GPU", F[k], n, differ);
        if (mpfr) printf(", %zu differ from MPFR", off);
        printf("\n");
        wrong += differ != 0 || off != 0;
        free(g);
        for (int j = 0; j < args; j++) free(p[j]);
    }
    return wrong;
}
