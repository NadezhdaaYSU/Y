// Y's F32 pow against the C library's F64 pow where that decides the
// rounding (taken to be off by up to 2^-49 of itself), else against MPFR.
// usage: powf SECONDS SEED
#include "common.h"
float y_powf(float, float);
int main(int c, char **v) {
    double seconds = atof(v[1]);
    seed = strtoull(v[2], 0, 10) * 0x7654321ull + 3;
    mpfr_set_emin(-148);
    mpfr_set_emax(128);
    mpfr_t x, y, z;
    mpfr_inits2(24, x, y, z, (mpfr_ptr)0);
    u64 n = 0, bad = 0, asked = 0;
    time_t start = time(0);
    while ((n & 4095) || difftime(time(0), start) < seconds) {
        int q = r64() % 8;
        float a, b;
        if (q < 2) {
            a = fb32((u32)(r64() % 0x7f800000u));
            b = (float)((u01() * 290 - 150) / log2(a));
        } else if (q == 2) {
            a = (float)(1 + ldexp(u01() - 0.5, -(int)(r64() % 22)));
            if (a == 1) a = 1.5f;
            b = (float)((u01() * 290 - 150) / log2(a));
        } else if (q == 3) {
            a = (float)(1 + r64() % 5000);
            b = (float)((int)(r64() % 30) - 6);
        } else if (q == 4) {
            a = (float)ldexp((double)(1 + r64() % 4096), -(int)(r64() % 20));
            b = (float)ldexp((double)((int)(r64() % 40) - 10), -(int)(r64() % 5));
        } else if (q == 5) {
            a = fb32((u32)r64());
            b = (float)((int)(r64() % 60) - 30);
        } else if (q == 6) {
            a = (float)ldexp(1 + u01(), (int)(r64() % 20) - 10);
            b = (float)ldexp(1 + u01(), (int)(r64() % 50) - 45);
        } else {
            a = fb32((u32)r64());
            b = fb32((u32)r64());
        }
        double d = pow((double)a, (double)b);
        float r = y_powf(a, b), l = (float)(d * (1 - 0x1p-49)), h = (float)(d * (1 + 0x1p-49));
        u32 want;
        if (d != d) want = 0x7fc00000u;
        else if (bf32(l) == bf32(h) && fabs(d) > 0x1p-1000 && fabs(d) < 0x1p1000) want = bf32(l);
        else {
            asked++;
            mpfr_set_flt(x, a, MPFR_RNDN);
            mpfr_set_flt(y, b, MPFR_RNDN);
            int t = mpfr_pow(z, x, y, MPFR_RNDN);
            mpfr_subnormalize(z, t, MPFR_RNDN);
            want = mpfr_nan_p(z) ? 0x7fc00000u : bf32(mpfr_get_flt(z, MPFR_RNDN));
        }
        if (bf32(r) != want && bad++ < 3) printf("BAD powf(%a, %a) = %a, right %08x\n", a, b, r, want);
        n++;
    }
    printf("powf seed %s: %llu checked, %llu by MPFR, %llu wrong\n", v[2], (unsigned long long)n,
           (unsigned long long)asked, (unsigned long long)bad);
    return bad != 0;
}
