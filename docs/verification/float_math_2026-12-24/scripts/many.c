// hash64 or hash32 of n values, for gpu_bits.py.
#include <stdint.h>
uint64_t hash64(uint64_t), hash32(uint32_t);
void many(int bits, long n, const void *x, uint64_t *out) {
#pragma omp parallel for num_threads(16)
    for (long i = 0; i < n; i++) out[i] = bits == 64 ? hash64(((const uint64_t *)x)[i]) : hash32(((const uint32_t *)x)[i]);
}
