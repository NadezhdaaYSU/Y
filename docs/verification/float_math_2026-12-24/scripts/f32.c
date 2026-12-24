// Every F32 argument in one slice of 2^32: Y's exp, log, sin, cos and sqrt
// against the C library's F64 function where that value, taken to be off by
// up to 2^-50 of itself, decides the rounding, and against MPFR where not.
// usage: f32 FUNCTION SLICE SLICES
#include "common.h"
float y_expf(float), y_logf(float), y_sinf(float), y_cosf(float), y_sqrtf(float);
int main(int c, char **v) {
    const char *names[] = {"exp", "log", "sin", "cos", "sqrt"};
    int k = 0;
    while (strcmp(v[1], names[k])) k++;
    u64 i = atoi(v[2]), n = atoi(v[3]), lo = (i << 32) / n, hi = ((i + 1) << 32) / n, bad = 0, asked = 0, sum = 0;
    mpfr_set_emin(-148);
    mpfr_set_emax(128);
    mpfr_t x, z;
    mpfr_inits2(24, x, z, (mpfr_ptr)0);
    for (u64 u = lo; u < hi; u++) {
        float a = fb32((u32)u);
        float r = k == 0 ? y_expf(a) : k == 1 ? y_logf(a) : k == 2 ? y_sinf(a) : k == 3 ? y_cosf(a) : y_sqrtf(a);
        double d = k == 0 ? exp((double)a) : k == 1 ? log((double)a) : k == 2 ? sin((double)a) : k == 3 ? cos((double)a) : sqrt((double)a);
        float l = (float)(d * (1 - 0x1p-50)), h = (float)(d * (1 + 0x1p-50));
        u32 want;
        if (d != d) want = 0x7fc00000u;
        else if (bf32(l) == bf32(h) && fabs(d) > 0x1p-1000) want = bf32(l);
        else {
            asked++;
            mpfr_set_flt(x, a, MPFR_RNDN);
            int t = k == 0   ? mpfr_exp(z, x, MPFR_RNDN)
                    : k == 1 ? mpfr_log(z, x, MPFR_RNDN)
                    : k == 2 ? mpfr_sin(z, x, MPFR_RNDN)
                    : k == 3 ? mpfr_cos(z, x, MPFR_RNDN)
                             : mpfr_sqrt(z, x, MPFR_RNDN);
            mpfr_subnormalize(z, t, MPFR_RNDN);
            want = bf32(mpfr_get_flt(z, MPFR_RNDN));
        }
        if (bf32(r) != want && bad++ < 3) printf("BAD %s(%a) = %a, right %08x\n", v[1], a, r, want);
        sum += mix((u32)u, bf32(r));
    }
    printf("%s slice %llu: %llu checked, %llu by MPFR, %llu wrong, sum %016llx\n", v[1], (unsigned long long)i,
           (unsigned long long)(hi - lo), (unsigned long long)asked, (unsigned long long)bad, (unsigned long long)sum);
    return bad != 0;
}
