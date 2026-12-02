#include <stdio.h>
#include <stdlib.h>
typedef struct { int *data; long len, cap; } vec;
static void push(vec *v, int x) {
    if (v->len == v->cap) { v->cap = v->cap ? v->cap * 2 : 8; v->data = realloc(v->data, v->cap * sizeof(int)); if (!v->data) exit(1); }
    v->data[v->len++] = x;
}
int main(void) {
    vec v = {0};
    for (long i = 0; i < 1000000; i++) push(&v, (int)(i % 1000));
    long n = v.len, s = 0;
    for (long r = 0; r < 2000; r++)
        for (long j = 0; j < n; j++) s += (v.data[j] ^ (int)r);
    printf("%ld\n", s);
    free(v.data);
    return 0;
}
