// Y's F64 functions against MPFR (53 bits, F64's exponents, subnormal
// results rounded once), bit for bit. A NaN must be 7ff8000000000000.
// usage: f64 FUNCTION SECONDS SEED
#include "common.h"
double y_exp(double), y_log(double), y_sin(double), y_cos(double), y_pow(double, double);
int main(int c, char **v) {
    const char *names[] = {"exp", "log", "sin", "cos", "pow"};
    int k = 0;
    while (strcmp(v[1], names[k])) k++;
    double seconds = atof(v[2]);
    seed = strtoull(v[3], 0, 10) * 0x1234567ull + 17;
    mpfr_set_emin(-1073);
    mpfr_set_emax(1024);
    mpfr_t x, y, z, half_pi, w;
    mpfr_inits2(53, x, y, z, (mpfr_ptr)0);
    mpfr_inits2(1400, half_pi, w, (mpfr_ptr)0);
    mpfr_const_pi(half_pi, MPFR_RNDN);
    mpfr_div_2ui(half_pi, half_pi, 1, MPFR_RNDN);
    u64 n = 0, bad = 0;
    time_t start = time(0);
    while ((n & 1023) || difftime(time(0), start) < seconds) {
        double a = 0, b = 0, r, m;
        int q = r64() % 8, t;
        if (k == 0) {
            a = q < 4 ? u01() * 1460 - 748 : q == 4 ? expo(-60, 9) : q == 5 ? fb(r64()) : q == 6 ? -(708 + u01() * 38) : few();
        } else if (k == 1) {
            a = q < 3    ? fabs(fb(r64()))
                : q == 3 ? 1 + ldexp(u01() - 0.5, -(int)(r64() % 50))
                : q == 4 ? fb(0x3ff0000000000000ull + (int64_t)(r64() % 200001) - 100000)
                : q == 5 ? u01() * 4
                : q == 6 ? fabs(few())
                         : fb(r64() & 0x000fffffffffffffull);
        } else if (k < 4) {
            if (q < 2) a = expo(-30, 3);
            else if (q == 2) a = expo(-30, 1023);
            else if (q == 3) a = expo(0, 60);
            else if (q == 4) a = few();
            else if (q == 5) a = fb(r64());
            else {  // the doubles next to a multiple of pi/2
                mpfr_set_ui(w, r64() >> (r64() % 60 + 1), MPFR_RNDN);
                mpfr_mul(w, w, half_pi, MPFR_RNDN);
                a = mpfr_get_d(w, MPFR_RNDN);
                if (q == 7) a += (double)((int)(r64() % 3) - 1) * ldexp(a, -52);
            }
        } else if (q == 0) {
            a = fabs(expo(-1022, 1023));
            b = (u01() * 2200 - 1100) / log2(a);
        } else if (q == 1) {
            a = 1 + ldexp(u01() - 0.5, -(int)(r64() % 50));
            if (a == 1) a = 1.5;
            b = (u01() * 2200 - 1100) / log2(a);
        } else if (q == 2) {
            a = fabs(few());
            b = r64() & 1 ? few() : -few();
        } else if (q == 3) {
            a = (double)(1 + r64() % 2000);
            b = (double)((int)(r64() % 80) - 10);
        } else if (q == 4) {
            a = (double)(1 + r64() % 20000) * 0.25;
            b = ldexp((double)((int)(r64() % 64) - 8), -(int)(r64() % 6));
        } else if (q == 5) {
            a = expo(-4, 4);
            b = (double)((int)(r64() % 200) - 100);
        } else if (q == 6) {
            a = r64() & 1 ? fb(r64() >> 12) : fabs(expo(-10, 10));
            b = expo(-60, 6);
        } else {
            a = fb(r64());
            b = fb(r64());
        }
        mpfr_set_d(x, a, MPFR_RNDN);
        if (k == 0) t = mpfr_exp(z, x, MPFR_RNDN), r = y_exp(a);
        else if (k == 1) t = mpfr_log(z, x, MPFR_RNDN), r = y_log(a);
        else if (k == 2) t = mpfr_sin(z, x, MPFR_RNDN), r = y_sin(a);
        else if (k == 3) t = mpfr_cos(z, x, MPFR_RNDN), r = y_cos(a);
        else mpfr_set_d(y, b, MPFR_RNDN), t = mpfr_pow(z, x, y, MPFR_RNDN), r = y_pow(a, b);
        mpfr_subnormalize(z, t, MPFR_RNDN);
        m = mpfr_get_d(z, MPFR_RNDN);
        if (bf(r) != (m != m ? 0x7ff8000000000000ull : bf(m))) {
            if (bad++ < 5) printf("BAD %s(%a, %a) = %a, MPFR %a\n", v[1], a, b, r, m);
        }
        n++;
    }
    printf("%s seed %s: %llu checked, %llu wrong\n", v[1], v[3], (unsigned long long)n, (unsigned long long)bad);
    return bad != 0;
}
