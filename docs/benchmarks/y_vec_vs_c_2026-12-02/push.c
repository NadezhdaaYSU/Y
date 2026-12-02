#include <stdio.h>
#include <stdlib.h>
typedef struct { long *data; long len, cap; } vec;
static void push(vec *v, long x) {
    if (v->len == v->cap) { v->cap = v->cap ? v->cap * 2 : 8; v->data = realloc(v->data, v->cap * sizeof(long)); if (!v->data) exit(1); }
    v->data[v->len++] = x;
}
int main(void) {
    long total = 0;
    for (long r = 0; r < 20; r++) {
        vec v = {0};
        for (long i = 0; i < 10000000; i++) push(&v, i);
        total += v.len + v.data[9999999];
        free(v.data);
    }
    printf("%ld\n", total);
    return 0;
}
