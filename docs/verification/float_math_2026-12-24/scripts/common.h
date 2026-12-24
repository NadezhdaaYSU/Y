// Shared by the C programs: random numbers (splitmix64) and float bits.
#include <math.h>
#include <mpfr.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
typedef uint64_t u64;
typedef uint32_t u32;
static u64 seed;
static u64 r64(void) {
    seed += 0x9E3779B97F4A7C15ull;
    u64 z = seed;
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
    return z ^ (z >> 31);
}
static double u01(void) { return (r64() >> 11) * 0x1p-53; }
static double fb(u64 b) { double d; memcpy(&d, &b, 8); return d; }
static u64 bf(double d) { u64 b; memcpy(&b, &d, 8); return b; }
static float fb32(u32 b) { float d; memcpy(&d, &b, 4); return d; }
static u32 bf32(float d) { u32 b; memcpy(&b, &d, 4); return b; }
// A random double with exponent lo to hi and a random sign.
static double expo(int lo, int hi) {
    double v = ldexp(1 + u01(), lo + (int)(r64() % (u64)(hi - lo + 1)));
    return r64() & 1 ? -v : v;
}
// A number with few significant bits.
static double few(void) {
    int b = 1 + r64() % 30;
    return ldexp((double)((r64() >> (64 - b)) | 1), (int)(r64() % 40) - 20);
}
// The checksum's hash of an F32 argument and result, as in kernels.py.
static u64 mix(u32 w, u32 r) {
    u64 m = ((u64)w << 32 | r) + 0x9E3779B97F4A7C15ull;
    m = (m ^ (m >> 30)) * 0xBF58476D1CE4E5B9ull;
    m = (m ^ (m >> 27)) * 0x94D049BB133111EBull;
    return m ^ (m >> 31);
}
