#include <stdint.h>
#include <stdio.h>
#include <string.h>
double poly_iv(int32_t n, int32_t which);
int main(void) {
    double a = poly_iv(1 << 22, 0), b = poly_iv(1 << 22, 1);
    uint64_t x, y; memcpy(&x, &a, 8); memcpy(&y, &b, 8);
    printf("checksum cpu poly_iv lo %016llx hi %016llx\n", (unsigned long long)x, (unsigned long long)y);
    return 0;
}
