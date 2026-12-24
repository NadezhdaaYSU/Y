// How often the 128-bit path does not decide an F64 result, and what it
// would have said. scan.ysu returns a marker where the program would take
// the slow path; fast.ysu rounds what it has. Every such argument goes to
// Y's own function and to MPFR too.
// usage: rate FUNCTION SECONDS SEED     made-up arguments
//        rate given < FILE              lines "FUNCTION X [Y]", F64 bits in hex
#include "common.h"
u64 lib_exp_f64(u64), lib_log_f64(u64), lib_sin_f64(u64), lib_cos_f64(u64), lib_pow_f64(u64, u64);
u64 fast_exp_f64(u64), fast_log_f64(u64), fast_sin_f64(u64), fast_cos_f64(u64), fast_pow_f64(u64, u64);
double y_exp(double), y_log(double), y_sin(double), y_cos(double), y_pow(double, double);
static const char *names[] = {"exp", "log", "sin", "cos", "pow"};
static u64 n, slow, alone, bad;
static mpfr_t A, B, Z;
static void one(int k, u64 x, u64 y) {
    n++;
    u64 r = k == 0 ? lib_exp_f64(x) : k == 1 ? lib_log_f64(x) : k == 2 ? lib_sin_f64(x) : k == 3 ? lib_cos_f64(x) : lib_pow_f64(x, y);
    if (r != 9221120237041090561ull) return;
    slow++;
    double a = fb(x), b = fb(y);
    mpfr_set_d(A, a, MPFR_RNDN), mpfr_set_d(B, b, MPFR_RNDN);
    int t = k == 0   ? mpfr_exp(Z, A, MPFR_RNDN)
            : k == 1 ? mpfr_log(Z, A, MPFR_RNDN)
            : k == 2 ? mpfr_sin(Z, A, MPFR_RNDN)
            : k == 3 ? mpfr_cos(Z, A, MPFR_RNDN)
                     : mpfr_pow(Z, A, B, MPFR_RNDN);
    mpfr_subnormalize(Z, t, MPFR_RNDN);
    u64 want = bf(mpfr_get_d(Z, MPFR_RNDN));
    u64 fast = k == 0 ? fast_exp_f64(x) : k == 1 ? fast_log_f64(x) : k == 2 ? fast_sin_f64(x) : k == 3 ? fast_cos_f64(x) : fast_pow_f64(x, y);
    double full = k == 0 ? y_exp(a) : k == 1 ? y_log(a) : k == 2 ? y_sin(a) : k == 3 ? y_cos(a) : y_pow(a, b);
    if (fast != want) alone++;
    if (bf(full) != want && bad++ < 3) printf("BAD %s(%a, %a) = %a\n", names[k], a, b, full);
}
static double e2(int lo, int hi) { return fabs(expo(lo, hi)); }
int main(int c, char **v) {
    mpfr_set_emin(-1073);
    mpfr_set_emax(1024);
    mpfr_inits2(53, A, B, Z, (mpfr_ptr)0);
    if (c == 2) {
        char name[8];
        unsigned long long x, y;
        char line[100];
        while (fgets(line, sizeof line, stdin)) {
            y = 0;
            if (sscanf(line, "%7s %llx %llx", name, &x, &y) < 2) return 2;
            int k = 0;
            while (strcmp(name, names[k])) k++;
            one(k, x, y);
        }
        printf("given: ");
    } else {
        int k = 0;
        while (strcmp(v[1], names[k])) k++;
        seed = strtoull(v[3], 0, 10) * 0x7654321ull + 11;
        double seconds = atof(v[2]);
        time_t start = time(0);
        while (difftime(time(0), start) < seconds) {
            for (int i = 0; i < 65536; i++) {
                if (k == 0) one(k, bf((r64() & 1 ? -1 : 1) * (r64() & 1 ? u01() * 700 : e2(-30, 9))), 0);
                else if (k == 1) one(k, bf(r64() & 1 ? e2(-1000, 1000) : 1 + ldexp(u01() - 0.5, -(int)(r64() % 30))), 0);
                else if (k < 4) one(k, bf(r64() & 1 ? e2(-20, 10) : e2(-20, 1000)), 0);
                else {
                    double a = r64() & 1 ? e2(-1000, 1000) : e2(-3, 3);
                    one(k, bf(a), bf((u01() * 2000 - 1000) / log2(a)));
                }
            }
        }
        printf("%s seed %s: ", v[1], v[3]);
    }
    printf("%llu calls, %llu not decided, %llu of them wrong without the slow path, %llu wrong with it\n", (unsigned long long)n,
           (unsigned long long)slow, (unsigned long long)alone, (unsigned long long)bad);
    return bad != 0;
}
