#include <stdio.h>
#include <stdlib.h>
typedef struct { int *data; long len, cap; } vec;
static void push(vec *v, int x) {
    if (v->len == v->cap) { v->cap = v->cap ? v->cap * 2 : 8; v->data = realloc(v->data, v->cap * sizeof(int)); if (!v->data) exit(1); }
    v->data[v->len++] = x;
}
int main(void) {
    long n = 4000000;
    vec perm = {0}, data = {0};
    long x = 12345;
    for (long i = 0; i < n; i++) {
        x = (x * 1103515245 + 12345) % 2147483648L;
        push(&perm, (int)(x % n));
        push(&data, (int)(i % 7));
    }
    long s = 0;
    for (long r = 0; r < 20; r++)
        for (long j = 0; j < n; j++) {
            int k = perm.data[j];
            s += data.data[k];
            data.data[k] = (data.data[k] + 1) % 7;
        }
    printf("%ld\n", s);
    free(perm.data); free(data.data);
    return 0;
}
