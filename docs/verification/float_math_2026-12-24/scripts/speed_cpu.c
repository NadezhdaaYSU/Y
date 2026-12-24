// ns per call on one CPU core: Y's functions (funcs.ll), the C library's and
// MPFR's (53 or 24 bits), in turn, ROUNDS rounds; the least time counts.
// The arguments are those of speed.py: |x| from 1/8 to 32, pow's y from -8 to 8.
// usage: speed_cpu ROUNDS
#include "common.h"
double y_exp(double), y_log(double), y_sin(double), y_cos(double), y_pow(double, double);
float y_expf(float), y_logf(float), y_sinf(float), y_cosf(float), y_powf(float, float);
enum { N = 4096 };
static double x[N], q[N], p[N], out[N];
static float xf[N], qf[N], pf[N], outf[N];
static mpfr_t A, B, Z;
static double m1(int (*f)(mpfr_ptr, mpfr_srcptr, mpfr_rnd_t), double a) {
    mpfr_set_d(A, a, MPFR_RNDN);
    f(Z, A, MPFR_RNDN);
    return mpfr_get_d(Z, MPFR_RNDN);
}
static double now(void) {
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return t.tv_sec * 1e9 + t.tv_nsec;
}
#define TIME(slot, repeats, statement)                              \
    do {                                                            \
        double t = now();                                           \
        for (int r = 0; r < repeats; r++) {                         \
            for (int i = 0; i < N; i++) statement;                  \
            __asm__ volatile("" : : "r"(out), "r"(outf) : "memory"); \
        }                                                           \
        t = (now() - t) / ((double)N * repeats);                    \
        if (t < best[slot]) best[slot] = t;                         \
    } while (0)
int main(int c, char **v) {
    seed = 1;
    for (int i = 0; i < N; i++) {
        q[i] = fabs(expo(-3, 4)), x[i] = r64() & 1 ? q[i] : -q[i], p[i] = expo(-5, 2);
        qf[i] = (float)q[i], xf[i] = (float)x[i], pf[i] = (float)p[i];
    }
    const char *names[] = {"exp", "log", "sin", "cos", "pow", "expf", "logf", "sinf", "cosf", "powf"};
    double best[30];
    for (int i = 0; i < 30; i++) best[i] = 1e18;
    for (int round = 0; round < atoi(v[1]); round++) {
        mpfr_inits2(53, A, B, Z, (mpfr_ptr)0);
        TIME(0, 40, out[i] = y_exp(x[i])); TIME(10, 200, out[i] = exp(x[i])); TIME(20, 2, out[i] = m1(mpfr_exp, x[i]));
        TIME(1, 40, out[i] = y_log(q[i])); TIME(11, 200, out[i] = log(q[i])); TIME(21, 2, out[i] = m1(mpfr_log, q[i]));
        TIME(2, 40, out[i] = y_sin(x[i])); TIME(12, 200, out[i] = sin(x[i])); TIME(22, 2, out[i] = m1(mpfr_sin, x[i]));
        TIME(3, 40, out[i] = y_cos(x[i])); TIME(13, 200, out[i] = cos(x[i])); TIME(23, 2, out[i] = m1(mpfr_cos, x[i]));
        TIME(4, 40, out[i] = y_pow(q[i], p[i])); TIME(14, 200, out[i] = pow(q[i], p[i]));
        TIME(24, 2, (mpfr_set_d(A, q[i], MPFR_RNDN), mpfr_set_d(B, p[i], MPFR_RNDN), mpfr_pow(Z, A, B, MPFR_RNDN), out[i] = mpfr_get_d(Z, MPFR_RNDN)));
        mpfr_clears(A, B, Z, (mpfr_ptr)0);
        mpfr_inits2(24, A, B, Z, (mpfr_ptr)0);
        TIME(5, 40, outf[i] = y_expf(xf[i])); TIME(15, 200, outf[i] = expf(xf[i])); TIME(25, 2, outf[i] = (float)m1(mpfr_exp, xf[i]));
        TIME(6, 40, outf[i] = y_logf(qf[i])); TIME(16, 200, outf[i] = logf(qf[i])); TIME(26, 2, outf[i] = (float)m1(mpfr_log, qf[i]));
        TIME(7, 40, outf[i] = y_sinf(xf[i])); TIME(17, 200, outf[i] = sinf(xf[i])); TIME(27, 2, outf[i] = (float)m1(mpfr_sin, xf[i]));
        TIME(8, 40, outf[i] = y_cosf(xf[i])); TIME(18, 200, outf[i] = cosf(xf[i])); TIME(28, 2, outf[i] = (float)m1(mpfr_cos, xf[i]));
        TIME(9, 40, outf[i] = y_powf(qf[i], pf[i])); TIME(19, 200, outf[i] = powf(qf[i], pf[i]));
        TIME(29, 2, (mpfr_set_flt(A, qf[i], MPFR_RNDN), mpfr_set_flt(B, pf[i], MPFR_RNDN), mpfr_pow(Z, A, B, MPFR_RNDN), outf[i] = mpfr_get_flt(Z, MPFR_RNDN)));
        mpfr_clears(A, B, Z, (mpfr_ptr)0);
    }
    // How often the C library's result is not the rounded one, on 2^23 more
    // arguments of the same kind. Y's is (the other programs of this record).
    int wrong[10] = {0};
    for (int i = 0; i < 1 << 23; i++) {
        double a = fabs(expo(-3, 4)), s = r64() & 1 ? a : -a, e = expo(-5, 2);
        float af = (float)a, sf = (float)s, ef = (float)e;
        wrong[0] += exp(s) != y_exp(s), wrong[1] += log(a) != y_log(a), wrong[2] += sin(s) != y_sin(s);
        wrong[3] += cos(s) != y_cos(s), wrong[4] += pow(a, e) != y_pow(a, e);
        wrong[5] += expf(sf) != y_expf(sf), wrong[6] += logf(af) != y_logf(af), wrong[7] += sinf(sf) != y_sinf(sf);
        wrong[8] += cosf(sf) != y_cosf(sf), wrong[9] += powf(af, ef) != y_powf(af, ef);
    }
    for (int i = 0; i < 10; i++)
        printf("%-5s Y %7.2f ns  C library %6.2f ns  MPFR %8.1f ns per call; the C library rounds %d of 8388608 wrongly\n", names[i], best[i],
               best[10 + i], best[20 + i], wrong[i]);
}
